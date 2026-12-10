// -------------------------------------------------------------------------------------------------
// SPDX-License-Identifier: MIT
//
// ADCCapture - triggered recording of one ADC input, or of all four at once, into on-chip memory.
//
//   4 ADC streams (128 bit = 8 samples per beat, 307.2 MHz)
//   one input:  input select -> pack 4 beats into one 512-bit word (32 samples) -> capture memory
//   all inputs: one beat of each stream per word, {s3, s2, s1, s0} (8 samples of each input)
//
// After a trigger the block skips `delay` words, then writes `nrows` consecutive words to the
// memory, which the processor reads back through the other memory port. The ADCs sample at
// 4915.2 MS/s and the RFDC decimates by 2 (2457.6 MS/s), from the same reference as the DACs,
// so a capture is coherent with playback.
//
// Sample-exact start: the packing of beats into words starts at the trigger, so the first
// recorded sample is always the first sample of the beat after the trigger cycle (in both modes;
// in all-inputs mode the four streams are recorded from the same cycle). (Packing in
// an external width converter made the start depend on the converter's free-running phase and
// moved it by 0 or 8 samples from capture to capture.)
//
// Inputs from AXI GPIOs are quasi-static levels: write the configuration before `arm`.
//
//   ctrl    [0] arm   [1] sw_trigger (rising edge, always accepted)
//           [4:2] extra trigger source: 0 none, 1 external pin, 2 DAC0 playback start,
//                 3 DAC2 playback start, 4 analog trigger (AnalogTrigger, see below)
//           [6:5] ADC input select (stream 0..3; 0 in all-inputs mode, its tvalid paces the record)
//           [7]   all inputs: record the four streams at once
//   delay   16-sample steps (2 beats, 6.51 ns) to skip between trigger and first recorded word
//   nrows   memory words to record (0 or more than the memory holds = whole memory)
//   status  [0] armed (waiting for a trigger)   [1] busy (delay or recording)   [2] done
//           [15] 1: this block has the all-inputs mode and 512-bit words
//           [29:16] words recorded
//
// The ADC streams are never back-pressured (tready is constant 1). All-inputs mode assumes the
// four streams are valid on the same cycles (the RFDC tiles share one fabric clock).
//
// The block also holds the analog trigger detector (AnalogTrigger.v), which watches one of the
// same four streams, packed into 16-sample words by a free-running packer per stream. Its `analog_trig` output is a trigger source here and for the DAC players.
// -------------------------------------------------------------------------------------------------
`timescale 1ns / 1ps

module ADCCapture #(
  parameter integer DWIDTH         = 512,          // memory word: 4 beats
  parameter integer SWIDTH         = 128,          // ADC stream beat: 8 samples
  parameter integer MEM_SIZE_BYTES = 524288
) (
  (* X_INTERFACE_PARAMETER = "MASTER_TYPE BRAM_CTRL, MEM_SIZE 524288, MEM_WIDTH 512" *)
  (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 BRAM_A DIN" *)
  output reg  [DWIDTH-1:0]   mem_wdata,
  (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 BRAM_A WE" *)
  output reg  [DWIDTH/8-1:0] mem_we,
  (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 BRAM_A EN" *)
  output wire                mem_en,
  (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 BRAM_A DOUT" *)
  input  wire [DWIDTH-1:0]   mem_rdata,
  (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 BRAM_A ADDR" *)
  output reg  [31:0]         mem_addr,
  (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 BRAM_A CLK" *)
  output wire                mem_clk,
  (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 BRAM_A RST" *)
  output wire                mem_rst,

  (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 axis_clk CLK" *)
  (* X_INTERFACE_PARAMETER = "ASSOCIATED_BUSIF s0_axis:s1_axis:s2_axis:s3_axis, ASSOCIATED_RESET axis_aresetn" *)
  input  wire                axis_clk,
  (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 axis_aresetn RST" *)
  input  wire                axis_aresetn,

  input  wire [SWIDTH-1:0]   s0_axis_tdata,
  input  wire                s0_axis_tvalid,
  output wire                s0_axis_tready,
  input  wire [SWIDTH-1:0]   s1_axis_tdata,
  input  wire                s1_axis_tvalid,
  output wire                s1_axis_tready,
  input  wire [SWIDTH-1:0]   s2_axis_tdata,
  input  wire                s2_axis_tvalid,
  output wire                s2_axis_tready,
  input  wire [SWIDTH-1:0]   s3_axis_tdata,
  input  wire                s3_axis_tvalid,
  output wire                s3_axis_tready,

  input  wire [31:0]         ctrl,
  input  wire [31:0]         delay,
  input  wire [31:0]         nrows,
  input  wire                ext_trigger,
  input  wire [31:0]         dac0_status,     // seq_status of the DAC0 player (bit 1 = running)
  input  wire [31:0]         dac2_status,
  output wire [31:0]         status,

  // analog trigger (see AnalogTrigger.v for the register layout)
  input  wire [31:0]         trig_ctrl,
  input  wire [31:0]         trig_thr,
  input  wire [31:0]         trig_release,
  output wire [31:0]         trig_status,
  output wire                analog_trig
);

  localparam integer ROWS  = MEM_SIZE_BYTES / (DWIDTH / 8);
  localparam integer RW    = $clog2(ROWS);
  localparam integer SHIFT = $clog2(DWIDTH / 8);

  localparam [2:0] C_IDLE = 3'd0, C_ARMED = 3'd1, C_DELAY = 3'd2, C_REC = 3'd3, C_DONE = 3'd4;

  assign mem_en  = 1'b1;
  assign mem_clk = axis_clk;
  assign mem_rst = ~axis_aresetn;

  assign s0_axis_tready = 1'b1;
  assign s1_axis_tready = 1'b1;
  assign s2_axis_tready = 1'b1;
  assign s3_axis_tready = 1'b1;

  // ------------------------------------------------------------ input select (registered)
  reg [SWIDTH-1:0] d_r = {SWIDTH{1'b0}};
  reg              v_r = 1'b0;
  reg [4*SWIDTH-1:0] a_r = {4*SWIDTH{1'b0}};   // all four streams, same cycle as d_r

  always @(posedge axis_clk) begin
    a_r <= {s3_axis_tdata, s2_axis_tdata, s1_axis_tdata, s0_axis_tdata};
    case (ctrl[6:5])
      2'd0:    begin d_r <= s0_axis_tdata; v_r <= s0_axis_tvalid; end
      2'd1:    begin d_r <= s1_axis_tdata; v_r <= s1_axis_tvalid; end
      2'd2:    begin d_r <= s2_axis_tdata; v_r <= s2_axis_tvalid; end
      default: begin d_r <= s3_axis_tdata; v_r <= s3_axis_tvalid; end
    endcase
  end

  // ------------------------------------------------------------ free-running packers (analog trigger)
  // Same word layout as an AXI-Stream width converter: first beat in the low half.
  wire [SWIDTH-1:0] sd [0:3];
  wire              sv [0:3];
  assign sd[0] = s0_axis_tdata;  assign sv[0] = s0_axis_tvalid;
  assign sd[1] = s1_axis_tdata;  assign sv[1] = s1_axis_tvalid;
  assign sd[2] = s2_axis_tdata;  assign sv[2] = s2_axis_tvalid;
  assign sd[3] = s3_axis_tdata;  assign sv[3] = s3_axis_tvalid;

  wire [DWIDTH-1:0] fp_w [0:3];
  wire              fp_v [0:3];

  genvar g;
  generate
    for (g = 0; g < 4; g = g + 1) begin : g_pack
      reg [SWIDTH-1:0] lo = {SWIDTH{1'b0}};
      reg [DWIDTH-1:0] w  = {DWIDTH{1'b0}};
      reg              h  = 1'b0;
      reg              v  = 1'b0;
      always @(posedge axis_clk) begin
        v <= 1'b0;
        if (!axis_aresetn) begin
          h <= 1'b0;
        end else if (sv[g]) begin
          if (h) begin
            w <= {sd[g], lo};
            v <= 1'b1;
          end else begin
            lo <= sd[g];
          end
          h <= ~h;
        end
      end
      assign fp_w[g] = w;
      assign fp_v[g] = v;
    end
  endgenerate

  // ------------------------------------------------------------ triggers
  (* ASYNC_REG = "TRUE" *) reg arm_1 = 1'b0, arm_2 = 1'b0;
  (* ASYNC_REG = "TRUE" *) reg swt_1 = 1'b0, swt_2 = 1'b0;
  (* ASYNC_REG = "TRUE" *) reg ext_1 = 1'b0, ext_2 = 1'b0;
  reg swt_3 = 1'b0, ext_3 = 1'b0, d0_1 = 1'b0, d2_1 = 1'b0, at_1 = 1'b0;

  AnalogTrigger u_atrig (
    .clk           (axis_clk),
    .aresetn       (axis_aresetn),
    .d0 (fp_w[0]), .d1 (fp_w[1]), .d2 (fp_w[2]), .d3 (fp_w[3]),
    .v0 (fp_v[0]), .v1 (fp_v[1]), .v2 (fp_v[2]), .v3 (fp_v[3]),
    .ctrl          (trig_ctrl),
    .thr           (trig_thr),
    .release_words (trig_release),
    .active        (analog_trig),
    .status        (trig_status)
  );

  wire trig = (swt_2 && !swt_3)
           || (ctrl[4:2] == 3'd1 && ext_2 && !ext_3)
           || (ctrl[4:2] == 3'd2 && dac0_status[1] && !d0_1)
           || (ctrl[4:2] == 3'd3 && dac2_status[1] && !d2_1)
           || (ctrl[4:2] == 3'd4 && analog_trig && !at_1);

  // ------------------------------------------------------------ recorder
  reg [2:0]    state      = C_IDLE;
  reg [31:0]   delay_left = 32'd0;
  reg [RW:0]   rows_left  = 0;
  reg [RW:0]   wr_row     = 0;
  // trigger-aligned packer: bc = beats since the trigger (mod 4), l0..l2 = beats held
  reg [1:0]        bc = 2'd0;
  reg [SWIDTH-1:0] l0 = {SWIDTH{1'b0}}, l1 = {SWIDTH{1'b0}}, l2 = {SWIDTH{1'b0}};
  wire             all_in  = ctrl[7];
  wire             word_ev = v_r && (all_in || bc == 2'd3);
  wire [DWIDTH-1:0] word   = all_in ? a_r : {d_r, l2, l1, l0};

  wire [RW:0] rows_cfg = (nrows == 32'd0 || nrows > ROWS) ? ROWS[RW:0] : nrows[RW:0];

  always @(posedge axis_clk) begin
    arm_1 <= ctrl[0];      arm_2 <= arm_1;
    swt_1 <= ctrl[1];      swt_2 <= swt_1;  swt_3 <= swt_2;
    ext_1 <= ext_trigger;  ext_2 <= ext_1;  ext_3 <= ext_2;
    d0_1  <= dac0_status[1];
    d2_1  <= dac2_status[1];
    at_1  <= analog_trig;

    mem_we <= {(DWIDTH/8){1'b0}};

    if (!axis_aresetn || !arm_2) begin
      state <= C_IDLE;
    end else begin
      case (state)
        C_IDLE: begin
          delay_left <= delay;
          rows_left  <= rows_cfg;
          wr_row     <= 0;
          state      <= C_ARMED;
        end

        C_ARMED: begin
          bc <= 2'd0;                      // packing starts with the beat after the trigger
          if (trig)
            state <= (delay_left == 32'd0) ? C_REC : C_DELAY;
        end

        C_DELAY: begin                     // counts 16-sample steps (2 beats) in both modes
          if (v_r) begin
            bc <= bc + 2'd1;
            if (bc[0]) begin
              delay_left <= delay_left - 32'd1;
              if (delay_left == 32'd1) begin
                state <= C_REC;
                bc    <= 2'd0;
              end
            end
          end
        end

        C_REC: begin
          if (v_r) begin
            bc <= bc + 2'd1;
            case (bc)
              2'd0:    l0 <= d_r;
              2'd1:    l1 <= d_r;
              2'd2:    l2 <= d_r;
              default: ;
            endcase
          end
          if (word_ev) begin
            mem_wdata <= word;
            mem_addr  <= {{(32-RW-1-SHIFT){1'b0}}, wr_row, {SHIFT{1'b0}}};
            mem_we    <= {(DWIDTH/8){1'b1}};
            wr_row    <= wr_row + 1'b1;
            rows_left <= rows_left - 1'b1;
            if (rows_left == 1)
              state <= C_DONE;
          end
        end

        default: ;   // C_DONE: wait for disarm
      endcase
    end
  end

  assign status = {{(15-RW){1'b0}}, wr_row, 1'b1, 12'd0,
                   (state == C_DONE), (state == C_DELAY || state == C_REC), (state == C_ARMED)};

  // mem_rdata is unused: this port only writes
  wire unused = &{1'b0, mem_rdata};

endmodule
