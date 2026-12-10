// -------------------------------------------------------------------------------------------------
// SPDX-License-Identifier: MIT
//
// SerrodyneGen - serrodyne ramp generator for one DAC channel, with a linear Doppler sweep.
// Sits between the on-chip-memory player and the rest of the DAC chain:
//
//   DACSeqStreamer --s_axis--> SerrodyneGen --m_axis--> DDR4Player / clock converter --> RFDC
//                              select = 0: passes s_axis through (one register stage)
//                              select = 1: generator output
//
// Up to 4 lines. The output is gated with a period of T samples; segment k of each period plays
// the sawtooth of line k (k = 0 while pos < e0, 1 while pos < e1, 2 while pos < e2, else 3).
// Every line has its own phase accumulator that keeps running while other segments play.
//
// Per 307.2 MHz clock (one beat of 32 samples) and line k:
//   phase_k += 32 * freq_k                                    (48 bit, 1 = 2^-48 cycles)
//   during the sweep: freq_k += sweep_k at the end of every U-th clock, up to clock N-1
// Per sample (lane i of the beat):
//   lane phase = (phase_k >> 21) + 1024 + i * (freq_k >>> 21)        (27 bit; +1024 rounds)
//   sample     = (({~p[26], p[25:11]}) * amp_k + 2^14) >>> 15         (-amp .. +amp sawtooth)
// firmware/serrodyne.py `expected()` is the bit-exact model of this.
//
//   idle (0) -> arm -> [run-in: start frequencies, no sweep] -> trigger -> N clocks of sweep
//            -> stop (0) | hold (final frequencies until disarm) | loop (restart at clock 0)
//               | repeat (final frequencies for H clocks, then restart at clock 0)
//
// The trigger restarts all accumulators and the period, so the output after the trigger is
// always the same. `arm` latches the configuration.
//
// Registers (AXI4-Lite, 32 bit, byte offsets; writes ignore WSTRB):
//   0x00 CTRL         [0] arm  [1] sw_trigger (rising edge)  [2] ext_trig_en  [4:3] end mode
//                     (0 stop, 1 hold, 2 loop, 3 repeat)  [5] select  [6] run-in
//   0x04 STATUS  (ro) [0] armed  [1] running  [2] done  [3] holding  [4] stall (sticky)
//                     [5] selected
//   0x08 PERIOD       [15:0] T in samples (values below 32 count as 32)
//   0x0C SEG01        [15:0] e0  [31:16] e1
//   0x10 SEG2         [15:0] e2
//   0x14 SWEEP_CLOCKS N (0 counts as 1)
//   0x18 STEP_CLOCKS  U (0 counts as 1)
//   0x1C ID      (ro) 0x53524447 "SRDG"
//   0x20 VERSION (ro) 0x00010100 = 1.1 (1.1 added repeat and HOLD_CLOCKS)
//   0x24 HOLD_CLOCKS  H, hold time of "repeat" (0 counts as 1)
//   0x40 + 0x20 k     line k: +0x00 FREQ_LO  +0x04 FREQ_HI [15:0]  +0x08 SWEEP_LO
//                     +0x0C SWEEP_HI [15:0]  +0x10 PHASE (start phase << 16)  +0x14 AMP [14:0]
//
// Status word for the ADC capture's "DAC start" trigger: run_status = seq_status_in with this
// generator's `running` ORed into bit 1, registered (the pass-through adds the same one clock).
// Back-pressure is not supported while playing (as in DACSeqStreamer); it sets `stall`.
// -------------------------------------------------------------------------------------------------
`timescale 1ns / 1ps
module SerrodyneGen #(
  parameter integer C_S_AXI_ADDR_WIDTH = 12
) (
  (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 axis_clk CLK" *)
  (* X_INTERFACE_PARAMETER = "ASSOCIATED_BUSIF s_axi:s_axis:m_axis, ASSOCIATED_RESET axis_aresetn" *)
  input  wire                          axis_clk,
  (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 axis_aresetn RST" *)
  (* X_INTERFACE_PARAMETER = "POLARITY ACTIVE_LOW" *)
  input  wire                          axis_aresetn,
  // AXI4-Lite registers
  input  wire [C_S_AXI_ADDR_WIDTH-1:0] s_axi_awaddr,
  input  wire [2:0]                    s_axi_awprot,
  input  wire                          s_axi_awvalid,
  output wire                          s_axi_awready,
  input  wire [31:0]                   s_axi_wdata,
  input  wire [3:0]                    s_axi_wstrb,
  input  wire                          s_axi_wvalid,
  output wire                          s_axi_wready,
  output wire [1:0]                    s_axi_bresp,
  output reg                           s_axi_bvalid,
  input  wire                          s_axi_bready,
  input  wire [C_S_AXI_ADDR_WIDTH-1:0] s_axi_araddr,
  input  wire [2:0]                    s_axi_arprot,
  input  wire                          s_axi_arvalid,
  output wire                          s_axi_arready,
  output reg  [31:0]                   s_axi_rdata,
  output wire [1:0]                    s_axi_rresp,
  output reg                           s_axi_rvalid,
  input  wire                          s_axi_rready,
  // sample streams (32 x int16 per beat, sample 0 in bits [15:0])
  input  wire [511:0]                  s_axis_tdata,
  input  wire                          s_axis_tvalid,
  output wire                          s_axis_tready,
  output reg  [511:0]                  m_axis_tdata,
  output reg                           m_axis_tvalid,
  input  wire                          m_axis_tready,
  // trigger and status
  input  wire                          ext_trigger,
  input  wire [31:0]                   seq_status_in,
  output reg  [31:0]                   run_status
);
  localparam [31:0] ID_VALUE = 32'h53524447;
  localparam [31:0] VERSION  = 32'h00010100;
  localparam [2:0] S_IDLE = 3'd0, S_ARMED = 3'd1, S_RUN = 3'd2, S_HOLD = 3'd3, S_DONE = 3'd4;
  localparam [1:0] E_STOP = 2'd0, E_HOLD = 2'd1, E_LOOP = 2'd2, E_REPEAT = 2'd3;
  localparam integer LAT = 10;          // stages from the engine registers to the lane result

  // ================================================================ AXI4-Lite register file
  reg  [31:0] r_ctrl = 32'd0;
  reg  [15:0] r_period = 16'd32, r_e0 = 16'd32, r_e1 = 16'd32, r_e2 = 16'd32;
  reg  [31:0] r_nclk = 32'd1, r_uclk = 32'd1, r_hclk = 32'd1;
  reg  [31:0] r_flo [0:3];
  reg  [15:0] r_fhi [0:3];
  reg  [31:0] r_slo [0:3];
  reg  [15:0] r_shi [0:3];
  reg  [31:0] r_ph  [0:3];
  reg  [14:0] r_amp [0:3];
  integer ri;
  initial for (ri = 0; ri < 4; ri = ri + 1) begin
    r_flo[ri] = 32'd0; r_fhi[ri] = 16'd0; r_slo[ri] = 32'd0; r_shi[ri] = 16'd0;
    r_ph[ri] = 32'd0;  r_amp[ri] = 15'd0;
  end

  wire       wr_go = s_axi_awvalid && s_axi_wvalid && !s_axi_bvalid;
  wire [7:0] wa    = s_axi_awaddr[7:0];
  wire [2:0] wk3   = wa[7:5] - 3'd2;
  wire       wline = (wa[7:5] >= 3'd2) && (wa[7:5] <= 3'd5);
  wire [1:0] wk    = wk3[1:0];
  assign s_axi_awready = wr_go;
  assign s_axi_wready  = wr_go;
  assign s_axi_bresp   = 2'b00;

  always @(posedge axis_clk) begin
    if (!axis_aresetn) begin
      s_axi_bvalid <= 1'b0;
      r_ctrl       <= 32'd0;
    end else begin
      if (wr_go)
        s_axi_bvalid <= 1'b1;
      else if (s_axi_bready)
        s_axi_bvalid <= 1'b0;
      if (wr_go && !wline) begin
        case (wa)
          8'h00: r_ctrl   <= s_axi_wdata;
          8'h08: r_period <= s_axi_wdata[15:0];
          8'h0C: begin r_e0 <= s_axi_wdata[15:0]; r_e1 <= s_axi_wdata[31:16]; end
          8'h10: r_e2     <= s_axi_wdata[15:0];
          8'h14: r_nclk   <= s_axi_wdata;
          8'h18: r_uclk   <= s_axi_wdata;
          8'h24: r_hclk   <= s_axi_wdata;
          default: ;
        endcase
      end
      if (wr_go && wline) begin
        case (wa[4:2])
          3'd0: r_flo[wk] <= s_axi_wdata;
          3'd1: r_fhi[wk] <= s_axi_wdata[15:0];
          3'd2: r_slo[wk] <= s_axi_wdata;
          3'd3: r_shi[wk] <= s_axi_wdata[15:0];
          3'd4: r_ph[wk]  <= s_axi_wdata;
          3'd5: r_amp[wk] <= s_axi_wdata[14:0];
          default: ;
        endcase
      end
    end
  end

  // read side
  reg  [2:0]  state = S_IDLE;
  reg         stall_q = 1'b0;
  wire [7:0]  ra    = s_axi_araddr[7:0];
  wire [2:0]  rk3   = ra[7:5] - 3'd2;
  wire        rline = (ra[7:5] >= 3'd2) && (ra[7:5] <= 3'd5);
  wire [1:0]  rk    = rk3[1:0];
  wire        st_running = (state == S_RUN) || (state == S_HOLD);
  wire [31:0] status_word = {26'd0, r_ctrl[5], stall_q, (state == S_HOLD), (state == S_DONE),
                             st_running, (state == S_ARMED)};
  assign s_axi_arready = !s_axi_rvalid;
  assign s_axi_rresp   = 2'b00;
  always @(posedge axis_clk) begin
    if (!axis_aresetn) begin
      s_axi_rvalid <= 1'b0;
    end else if (s_axi_arvalid && !s_axi_rvalid) begin
      s_axi_rvalid <= 1'b1;
      if (rline) begin
        case (ra[4:2])
          3'd0:    s_axi_rdata <= r_flo[rk];
          3'd1:    s_axi_rdata <= {16'd0, r_fhi[rk]};
          3'd2:    s_axi_rdata <= r_slo[rk];
          3'd3:    s_axi_rdata <= {16'd0, r_shi[rk]};
          3'd4:    s_axi_rdata <= r_ph[rk];
          3'd5:    s_axi_rdata <= {17'd0, r_amp[rk]};
          default: s_axi_rdata <= 32'd0;
        endcase
      end else begin
        case (ra)
          8'h00:   s_axi_rdata <= r_ctrl;
          8'h04:   s_axi_rdata <= status_word;
          8'h08:   s_axi_rdata <= {16'd0, r_period};
          8'h0C:   s_axi_rdata <= {r_e1, r_e0};
          8'h10:   s_axi_rdata <= {16'd0, r_e2};
          8'h14:   s_axi_rdata <= r_nclk;
          8'h18:   s_axi_rdata <= r_uclk;
          8'h1C:   s_axi_rdata <= ID_VALUE;
          8'h20:   s_axi_rdata <= VERSION;
          8'h24:   s_axi_rdata <= r_hclk;
          default: s_axi_rdata <= 32'd0;
        endcase
      end
    end else if (s_axi_rready) begin
      s_axi_rvalid <= 1'b0;
    end
  end

  // ================================================================ control
  wire c_arm    = r_ctrl[0];
  wire c_swt    = r_ctrl[1];
  wire c_ext_en = r_ctrl[2];
  wire c_sel    = r_ctrl[5];
  wire active   = axis_aresetn && c_arm;
  reg  swt_q = 1'b0;
  (* ASYNC_REG = "TRUE" *) reg ext_1 = 1'b0, ext_2 = 1'b0;
  reg  ext_3 = 1'b0;
  wire trig = (c_swt && !swt_q) || (c_ext_en && ext_2 && !ext_3);

  // configuration latched at arm
  reg  [15:0] T_l = 16'd32, e0_l = 16'd32, e1_l = 16'd32, e2_l = 16'd32;
  reg  [31:0] n_m1_l = 32'd0, u_m1_l = 32'd0, h_m1_l = 32'd0;
  reg  [1:0]  end_l = E_STOP;
  reg         runin_l = 1'b0;
  reg  [47:0] f0_l [0:3];
  reg  [47:0] df_l [0:3];
  reg  [47:0] p0_l [0:3];
  reg  [14:0] amp_l [0:3];

  // engine: the state of the beat that is presented this clock
  reg  [47:0] phi [0:3];
  reg  [47:0] frq [0:3];
  reg  [15:0] pos  = 16'd0;            // sample position of lane 0 in the period
  reg  [16:0] posT = 17'd0;            // pos - T (negative)
  reg  [31:0] m_rem = 32'd0;           // clocks of the sweep left after this one
  reg  [31:0] s_rem = 32'd0;           // clocks of the current step left after this one
  reg         last = 1'b0;             // m_rem == 0: last clock of the sweep
  reg  [31:0] h_rem = 32'd0;           // clocks of the "repeat" hold left after this one
  reg         h_last = 1'b0;           // h_rem == 0: last clock of the hold
  reg         step_now = 1'b0;         // s_rem == 0: the frequencies step after this clock
  reg         eng_on = 1'b0;           // output this beat
  reg         fresh = 1'b1;            // first clock after arm
  initial for (ri = 0; ri < 4; ri = ri + 1) begin
    f0_l[ri] = 48'd0; df_l[ri] = 48'd0; p0_l[ri] = 48'd0; amp_l[ri] = 15'd0;
    phi[ri] = 48'd0;  frq[ri] = 48'd0;
  end

  wire in_run    = (state == S_RUN);
  wire armed_now = (state == S_ARMED);
  wire in_hold   = (state == S_HOLD);
  wire do_reload = active && ((armed_now && (trig || fresh)) ||
                              (in_run && last && end_l == E_LOOP) ||
                              (in_hold && h_last && end_l == E_REPEAT));
  wire do_adv    = active && !do_reload &&
                   ((armed_now && runin_l) || (in_run && !(last && end_l == E_STOP)) ||
                    in_hold);
  wire do_sweep  = in_run && !last;
  // next position: pos + 32 (mod T)
  wire [16:0] pos_b  = posT + 17'd32;                  // pos + 32 - T
  wire        pos_wr = !pos_b[16];                     // pos + 32 >= T
  wire [15:0] pos_n  = pos_wr ? pos_b[15:0] : pos + 16'd32;
  wire [16:0] posT_n = pos_wr ? pos_b - {1'b0, T_l} : pos_b;

  always @(posedge axis_clk) begin
    swt_q <= c_swt;
    ext_1 <= ext_trigger;
    ext_2 <= ext_1;
    ext_3 <= ext_2;
    if (!active) begin
      state  <= S_IDLE;
      eng_on <= 1'b0;
      fresh  <= 1'b1;
      if (!axis_aresetn)
        stall_q <= 1'b0;
    end else begin
      case (state)
        S_IDLE: begin
          T_l     <= (r_period < 16'd32) ? 16'd32 : r_period;
          e0_l    <= r_e0;
          e1_l    <= r_e1;
          e2_l    <= r_e2;
          n_m1_l  <= (r_nclk == 32'd0) ? 32'd0 : r_nclk - 32'd1;
          u_m1_l  <= (r_uclk == 32'd0) ? 32'd0 : r_uclk - 32'd1;
          h_m1_l  <= (r_hclk == 32'd0) ? 32'd0 : r_hclk - 32'd1;
          end_l   <= r_ctrl[4:3];
          runin_l <= r_ctrl[6];
          stall_q <= 1'b0;
          fresh   <= 1'b1;
          eng_on  <= 1'b0;
          state   <= S_ARMED;
        end
        S_ARMED: begin
          fresh <= 1'b0;
          if (trig) begin
            state  <= S_RUN;
            eng_on <= 1'b1;
          end else begin
            eng_on <= runin_l;
          end
        end
        S_RUN: begin
          if (last) begin
            case (end_l)
              E_HOLD, E_REPEAT: state <= S_HOLD;
              E_LOOP:  ;
              default: begin state <= S_DONE; eng_on <= 1'b0; end
            endcase
          end
        end
        S_HOLD: if (end_l == E_REPEAT && h_last) state <= S_RUN;
        default: eng_on <= 1'b0;                       // S_DONE
      endcase
      if (st_running && !m_axis_tready)
        stall_q <= 1'b1;
    end
  end

  // position and sweep counters (down-counters with registered zero flags, so the enables
  // of the wide accumulators do not wait for 32-bit compares)
  always @(posedge axis_clk) begin
    if (do_reload) begin
      pos      <= 16'd0;
      posT     <= 17'd0 - {1'b0, T_l};
      m_rem    <= n_m1_l;
      last     <= (n_m1_l == 32'd0);
      s_rem    <= u_m1_l;
      step_now <= (u_m1_l == 32'd0);
    end else if (do_adv) begin
      pos  <= pos_n;
      posT <= posT_n;
      if (do_sweep) begin
        m_rem <= m_rem - 32'd1;
        last  <= (m_rem == 32'd1);
        if (step_now) begin
          s_rem    <= u_m1_l;
          step_now <= (u_m1_l == 32'd0);
        end else begin
          s_rem    <= s_rem - 32'd1;
          step_now <= (s_rem == 32'd1);
        end
      end
    end
    // "repeat" hold: H clocks from the one after the last sweep clock, then reload
    if (in_run && last) begin
      h_rem  <= h_m1_l;
      h_last <= (h_m1_l == 32'd0);
    end else if (in_hold) begin
      h_rem  <= h_rem - 32'd1;
      h_last <= (h_rem == 32'd1);
    end
  end

  // per line: latch, accumulators, beat-level pipeline (shared by all lanes)
  reg [26:0] b1_c [0:3], b2_c [0:3], b3_c [0:3];
  reg [26:0] b1_a [0:3], b2_a [0:3], b3_a [0:3];
  genvar gl;
  generate
    for (gl = 0; gl < 4; gl = gl + 1) begin : g_line
      always @(posedge axis_clk) begin
        if (active && state == S_IDLE) begin
          f0_l[gl]  <= {r_fhi[gl], r_flo[gl]};
          df_l[gl]  <= {r_shi[gl], r_slo[gl]};
          p0_l[gl]  <= {r_ph[gl], 16'd0};
          amp_l[gl] <= r_amp[gl];
        end
        if (do_reload) begin
          phi[gl] <= p0_l[gl];
          frq[gl] <= f0_l[gl];
        end else if (do_adv) begin
          phi[gl] <= phi[gl] + {frq[gl][42:0], 5'd0};
          if (do_sweep && step_now)
            frq[gl] <= frq[gl] + df_l[gl];
        end
        b1_c[gl] <= phi[gl][47:21] + 27'd1024;
        b1_a[gl] <= frq[gl][47:21];
        b2_c[gl] <= b1_c[gl];
        b2_a[gl] <= b1_a[gl];
        b3_c[gl] <= b2_c[gl];
        b3_a[gl] <= b2_a[gl];
      end
    end
  endgenerate

  reg [LAT-1:0] on_d = {LAT{1'b0}};
  always @(posedge axis_clk)
    on_d <= {on_d[LAT-2:0], eng_on};

  // ================================================================ 32 lanes
  wire [511:0] gen_word;
  genvar gi;
  generate
    for (gi = 0; gi < 32; gi = gi + 1) begin : g_lane
      localparam [5:0] LANE = gi;
      reg  [16:0]        q = 17'd0, qt = 17'd0;              // stage 1
      reg  [15:0]        p = 16'd0;                          // stage 2
      reg                lt0 = 1'b0, lt1 = 1'b0, lt2 = 1'b0; // stage 3
      reg  [26:0]        c_s = 27'd0;                        // stage 4
      reg  signed [26:0] a_s = 27'sd0;
      reg  [14:0]        amp_s = 15'd0;
      reg  signed [26:0] d1_a = 27'sd0;                      // stage 5
      reg  [26:0]        d1_c = 27'd0;
      reg  [14:0]        d1_amp = 15'd0;
      (* use_dsp = "yes" *) reg signed [32:0] d2_m = 33'sd0; // stage 6
      reg  [26:0]        d2_c = 27'd0;
      reg  [14:0]        d2_amp = 15'd0;
      reg  [26:0]        d3_p = 27'd0;                       // stage 7
      reg  [14:0]        d3_amp = 15'd0;
      reg  signed [15:0] e1_s = 16'sd0;                      // stage 8
      reg  signed [15:0] e1_amp = 16'sd0;
      reg  signed [31:0] e2_m = 32'sd0;                      // stage 9
      reg  signed [31:0] e3_r = 32'sd0;                      // stage 10
      always @(posedge axis_clk) begin
        q    <= {1'b0, pos} + {11'd0, LANE};
        qt   <= posT + {11'd0, LANE};
        p    <= qt[16] ? q[15:0] : qt[15:0];
        lt0  <= (p < e0_l);
        lt1  <= (p < e1_l);
        lt2  <= (p < e2_l);
        if (lt0)      begin c_s <= b3_c[0]; a_s <= b3_a[0]; amp_s <= amp_l[0]; end
        else if (lt1) begin c_s <= b3_c[1]; a_s <= b3_a[1]; amp_s <= amp_l[1]; end
        else if (lt2) begin c_s <= b3_c[2]; a_s <= b3_a[2]; amp_s <= amp_l[2]; end
        else          begin c_s <= b3_c[3]; a_s <= b3_a[3]; amp_s <= amp_l[3]; end
        d1_a   <= a_s;
        d1_c   <= c_s;
        d1_amp <= amp_s;
        d2_m   <= d1_a * $signed({1'b0, LANE});
        d2_c   <= d1_c;
        d2_amp <= d1_amp;
        d3_p   <= d2_m[26:0] + d2_c;
        d3_amp <= d2_amp;
        e1_s   <= {~d3_p[26], d3_p[25:11]};
        e1_amp <= {1'b0, d3_amp};
        e2_m   <= e1_s * e1_amp;
        e3_r   <= e2_m + 32'sd16384;
      end
      assign gen_word[16*gi +: 16] = e3_r[30:15];
    end
  endgenerate

  // ================================================================ output
  assign s_axis_tready = m_axis_tready;
  always @(posedge axis_clk) begin
    m_axis_tdata  <= c_sel ? (on_d[LAT-1] ? gen_word : 512'd0) : s_axis_tdata;
    m_axis_tvalid <= c_sel ? axis_aresetn : s_axis_tvalid;
    run_status    <= {seq_status_in[31:2], seq_status_in[1] | st_running, seq_status_in[0]};
  end
endmodule
