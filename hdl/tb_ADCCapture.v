// -------------------------------------------------------------------------------------------------
// SPDX-License-Identifier: MIT
//
// Self-checking testbench for ADCCapture.
//
//   iverilog -g2012 -o tb_adc hdl/tb_ADCCapture.v fpga/src/rtl/ADCCapture.v \
//            fpga/src/rtl/AnalogTrigger.v && vvp tb_adc
//
// Stream s carries the 128-bit beat {s, n} for its n-th valid beat, with random gaps (or none,
// like the RFDC). Every word written to the memory port must hold four consecutive beats of the
// selected stream, lowest lane first, and continue the count without a skip. In all-inputs mode
// lane s must hold stream s, all four lanes the same beat (the counters are restarted together).
// Sample-exact start: with gap-free streams and a synchronous trigger (DAC0 start), the first
// recorded beat must be the same number of beats after the trigger for every trigger phase.
// The same scenarios run on the Python model in tests/test_adc_capture_model.py.
// -------------------------------------------------------------------------------------------------
`timescale 1ns / 1ps

module tb_ADCCapture;

  reg clk = 1'b0;
  always #1.6275 clk = ~clk;

  reg          aresetn = 1'b0;
  reg  [31:0]  ctrl = 32'd0, delay = 32'd0, nrows = 32'd0;
  reg          ext_trigger = 1'b0;
  reg  [31:0]  dac0_status = 32'd0, dac2_status = 32'd0;
  wire [31:0]  status;

  reg  [127:0] td [0:3];
  reg          gaps = 1'b1;
  reg          tv [0:3];
  reg  [31:0]  n  [0:3];
  reg          restart = 1'b0;                 // all counters back to 0 together
  integer s;

  initial for (s = 0; s < 4; s = s + 1) begin td[s] = 128'd0; tv[s] = 1'b0; n[s] = 32'd0; end

  always @(posedge clk)
    for (s = 0; s < 4; s = s + 1) begin
      if (!gaps || $urandom % 4 != 0) begin
        tv[s] <= 1'b1;
        td[s] <= {88'd0, s[7:0], n[s]};
        n[s]  <= restart ? 32'd0 : n[s] + 32'd1;
      end else begin
        tv[s] <= 1'b0;
        td[s] <= {128{1'b1}};
      end
    end

  wire [511:0] wdata;
  wire [63:0]  we;
  wire [31:0]  addr;

  ADCCapture uut (
    .mem_wdata (wdata), .mem_we (we), .mem_en (), .mem_rdata (512'd0), .mem_addr (addr),
    .mem_clk (), .mem_rst (),
    .axis_clk (clk), .axis_aresetn (aresetn),
    .s0_axis_tdata (td[0]), .s0_axis_tvalid (tv[0]), .s0_axis_tready (),
    .s1_axis_tdata (td[1]), .s1_axis_tvalid (tv[1]), .s1_axis_tready (),
    .s2_axis_tdata (td[2]), .s2_axis_tvalid (tv[2]), .s2_axis_tready (),
    .s3_axis_tdata (td[3]), .s3_axis_tvalid (tv[3]), .s3_axis_tready (),
    .ctrl (ctrl), .delay (delay), .nrows (nrows), .ext_trigger (ext_trigger),
    .dac0_status (dac0_status), .dac2_status (dac2_status), .status (status),
    .trig_ctrl (32'd0), .trig_thr (32'd0), .trig_release (32'd0), .trig_status (), .analog_trig ()
  );

  // ------------------------------------------------------------ memory port checker
  integer errors = 0;
  integer last_offset = 0;
  integer written = 0;
  reg [31:0] first_n, prev_n;
  reg [7:0]  want_adc;

  reg        all_mode = 1'b0;
  integer    k;

  always @(posedge clk)
    if (we != 64'd0) begin
      if (we !== {64{1'b1}} || addr !== written * 64) begin
        errors = errors + 1; $display("ERROR: bad write strobe or address %h at %0t", addr, $time);
      end
      for (k = 0; k < 4; k = k + 1) begin
        if (wdata[128*k+32 +: 8] !== (all_mode ? k[7:0] : want_adc)) begin
          errors = errors + 1; $display("ERROR: lane %0d from stream %0d", k, wdata[128*k+32 +: 8]);
        end
        if (wdata[128*k +: 32] !== wdata[31:0] + (all_mode ? 0 : k)) begin
          errors = errors + 1; $display("ERROR: lane %0d holds beat %0d, lane 0 beat %0d", k, wdata[128*k +: 32], wdata[31:0]);
        end
      end
      if (written == 0) first_n = wdata[31:0];
      else if (wdata[31:0] !== prev_n + 1) begin
        errors = errors + 1; $display("ERROR: skipped from %0d to %0d", prev_n, wdata[31:0]);
      end
      prev_n = all_mode ? wdata[31:0] : wdata[415:384];
      written = written + 1;
    end

  task run;
    input [1:0]   adc;
    input integer rows;
    input integer dly;
    input [2:0]   source;      // 0 software, 1 external, 2 DAC0 start
    reg [31:0]    n_at_trigger;
    integer       phase;
    begin
      ctrl = 32'd0;
      repeat (6) @(posedge clk);
      written = 0; want_adc = {6'd0, adc};
      nrows = rows; delay = dly;
      ctrl = (adc << 5) | (source << 2) | (all_mode << 7);
      repeat (3) @(posedge clk);
      ctrl[0] = 1'b1;
      wait (status[0]);
      repeat (20) @(posedge clk);
      if (written != 0) begin errors = errors + 1; $display("ERROR: write before trigger"); end
      n_at_trigger = n[adc];
      case (source)
        3'd0: begin ctrl[1] = 1'b1; repeat (4) @(posedge clk); ctrl[1] = 1'b0; end
        3'd1: begin #4.3 ext_trigger = 1'b1; end
        default: begin @(posedge clk); n_at_trigger = n[adc]; dac0_status <= 32'd2; end
      endcase
      wait (status[2]);
      repeat (4) @(posedge clk);
      ext_trigger = 1'b0; dac0_status = 32'd0;
      if (written != rows || status[29:16] != rows || !status[15]) begin
        errors = errors + 1; $display("ERROR: %0d words written, status says %0d, expected %0d", written, status[29:16], rows);
      end
      if (first_n - n_at_trigger < 2 * dly || first_n - n_at_trigger > 2 * dly + 24) begin
        errors = errors + 1; $display("ERROR: first beat %0d beats after the trigger, delay was %0d words", first_n - n_at_trigger, dly);
      end
      last_offset = first_n - n_at_trigger;
      $display("  %s %0d, %0d words, delay %0d, source %0d: ok so far (%0d errors)", all_mode ? "all, pace" : "adc", adc, rows, dly, source, errors);
    end
  endtask

  initial begin
    repeat (10) @(posedge clk);
    aresetn = 1'b1;
    repeat (10) @(posedge clk);
    run(2'd0, 1, 0, 3'd0);
    run(2'd1, 100, 0, 3'd0);
    run(2'd2, 300, 500, 3'd0);
    run(2'd3, 64, 0, 3'd1);
    run(2'd0, 64, 7, 3'd2);
    run(2'd1, 8192, 0, 3'd0);
    // sample-exact start
    gaps = 1'b0;
    repeat (10) @(posedge clk);
    begin : exact
      integer k, ref_offset;
      for (k = 0; k < 8; k = k + 1) begin
        repeat (k) @(posedge clk);          // shift the trigger by k cycles
        run(2'd2, 32, 0, 3'd2);
        if (k == 0) ref_offset = last_offset;
        else if (last_offset != ref_offset) begin
          errors = errors + 1;
          $display("ERROR: start moved: %0d beats after the trigger, first run %0d", last_offset, ref_offset);
        end
      end
      $display("  sample-exact start: first beat %0d beats after the trigger in all 8 phases", ref_offset);
      for (k = 0; k < 8; k = k + 1) begin
        repeat (k) @(posedge clk);
        run(2'd2, 32, 5, 3'd2);
        if (last_offset != ref_offset + 10) begin
          errors = errors + 1;
          $display("ERROR: with delay 5 words: %0d beats, expected %0d", last_offset, ref_offset + 10);
        end
      end
      // all four inputs at once: same first beat as one input, every lane aligned
      restart = 1'b1; @(posedge clk); restart = 1'b0;
      all_mode = 1'b1;
      for (k = 0; k < 8; k = k + 1) begin
        repeat (k) @(posedge clk);
        run(2'd0, 40, (k % 2) * 3, 3'd2);
        if (last_offset != ref_offset + (k % 2) * 6) begin
          errors = errors + 1;
          $display("ERROR: all inputs: first beat %0d beats after the trigger, expected %0d", last_offset, ref_offset + (k % 2) * 6);
        end
      end
      run(2'd0, 8192, 0, 3'd0);
      $display("  all inputs: four aligned lanes, first beat %0d beats after the trigger", ref_offset);
    end
    if (errors == 0) $display("PASS: capture tests, no errors");
    else $display("FAIL: %0d errors", errors);
    $finish;
  end

  initial begin #2000000; $display("FAIL: global timeout"); $finish; end

endmodule
