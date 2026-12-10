// -------------------------------------------------------------------------------------------------
// SPDX-License-Identifier: MIT
//
// Self-checking testbench for SerrodyneGen. The expected samples come from the bit-exact model
// in firmware/serrodyne.py (hdl/model/serrodyne_vectors.py writes them, together with the
// driver's own register writes). Run with hdl/run_tb_serrodyne.sh.
//
// Every case: configure through AXI4-Lite exactly as the driver does, arm, trigger (software or
// external pin, after a different delay each time), then compare every output beat with the
// model, sample-exactly, at a trigger-to-output delay that must be the same in all cases.
// Also: run-in output before the trigger, status bits, ID, register read-back, pass-through of
// the sequencer stream and its status word.
// -------------------------------------------------------------------------------------------------
`timescale 1ns / 1ps
module tb_SerrodyneGen;
  localparam integer MAX_CASES = 16, MAX_REGS = 1024, MAX_EXP = 4096, HIST = 4096;
  localparam [11:0] A_CTRL = 12'h000, A_STATUS = 12'h004, A_PERIOD = 12'h008, A_ID = 12'h01C;
  localparam [31:0] ARM = 32'h1, SWT = 32'h2, SEL = 32'h20;

  reg clk = 1'b0;
  always #1.6276 clk = ~clk;                         // 307.2 MHz
  reg aresetn = 1'b0;

  reg  [11:0]  awaddr = 0, araddr = 0;
  reg          awvalid = 0, wvalid = 0, arvalid = 0;
  reg  [31:0]  wdata = 0;
  wire         awready, wready, bvalid, arready, rvalid;
  wire [1:0]   bresp, rresp;
  wire [31:0]  rdata;
  reg  [511:0] s_tdata = 0;
  reg          s_tvalid = 1'b1;
  wire         s_tready;
  wire [511:0] m_tdata;
  wire         m_tvalid;
  reg          ext_trigger = 1'b0;
  reg  [31:0]  seq_status = 32'h0;
  wire [31:0]  run_status;

  SerrodyneGen dut (
    .axis_clk(clk), .axis_aresetn(aresetn),
    .s_axi_awaddr(awaddr), .s_axi_awprot(3'd0), .s_axi_awvalid(awvalid), .s_axi_awready(awready),
    .s_axi_wdata(wdata), .s_axi_wstrb(4'hF), .s_axi_wvalid(wvalid), .s_axi_wready(wready),
    .s_axi_bresp(bresp), .s_axi_bvalid(bvalid), .s_axi_bready(1'b1),
    .s_axi_araddr(araddr), .s_axi_arprot(3'd0), .s_axi_arvalid(arvalid), .s_axi_arready(arready),
    .s_axi_rdata(rdata), .s_axi_rresp(rresp), .s_axi_rvalid(rvalid), .s_axi_rready(1'b1),
    .s_axis_tdata(s_tdata), .s_axis_tvalid(s_tvalid), .s_axis_tready(s_tready),
    .m_axis_tdata(m_tdata), .m_axis_tvalid(m_tvalid), .m_axis_tready(1'b1),
    .ext_trigger(ext_trigger), .seq_status_in(seq_status), .run_status(run_status)
  );

  // ------------------------------------------------------------------ AXI4-Lite master
  task axi_write(input [11:0] a, input [31:0] d);
    begin
      @(negedge clk);
      awaddr = a; wdata = d; awvalid = 1'b1; wvalid = 1'b1;
      while (!awready) @(negedge clk);
      @(posedge clk); #0.1;
      awvalid = 1'b0; wvalid = 1'b0;
      while (!bvalid) @(posedge clk);
    end
  endtask

  task axi_read(input [11:0] a, output [31:0] d);
    begin
      @(negedge clk);
      araddr = a; arvalid = 1'b1;
      while (!arready) @(negedge clk);
      @(posedge clk); #0.1;
      arvalid = 1'b0;
      while (!rvalid) @(posedge clk);
      d = rdata;
      @(posedge clk);
    end
  endtask

  // ------------------------------------------------------------------ output history
  integer     cyc = 0, trig_cyc = -1;
  reg [511:0] hist [0:HIST-1];
  always @(posedge clk) begin
    hist[cyc % HIST] <= m_tdata;
    if (dut.trig && dut.state == 3'd1 && dut.active)
      trig_cyc <= cyc;
    cyc <= cyc + 1;
  end

  // ------------------------------------------------------------------ vectors
  reg [127:0] cases [0:MAX_CASES-1];
  reg [63:0]  regs  [0:MAX_REGS-1];
  reg [511:0] exp   [0:MAX_EXP-1];
  reg [511:0] runin [0:63];
  integer errors = 0, n_cases = 0, latency = -1;

  task report_beat(input integer j, input [511:0] want, input [511:0] got);
    integer i;
    begin
      for (i = 0; i < 32; i = i + 1)
        if (want[16*i +: 16] !== got[16*i +: 16]) begin
          $display("    beat %0d lane %0d: expected %0d, got %0d", j, i,
                   $signed(want[16*i +: 16]), $signed(got[16*i +: 16]));
          i = 32;
        end
    end
  endtask

  integer c, rp, j, k, off, n_check, t0, bad, found, arm_cyc;
  reg [31:0] ctrl, flags, st, rd;

  initial begin
    $readmemh("srdg_cases.hex", cases);
    $readmemh("srdg_regs.hex", regs);
    $readmemh("srdg_exp.hex", exp);
    $readmemh("srdg_runin.hex", runin);
    for (c = 0; c < MAX_CASES; c = c + 1)
      if (cases[c] !== 128'bx) n_cases = c + 1;
    repeat (10) @(posedge clk);
    aresetn = 1'b1;
    repeat (5) @(posedge clk);

    axi_read(A_ID, rd);
    if (rd !== 32'h53524447) begin errors = errors + 1; $display("ERROR: ID 0x%08X", rd); end

    rp = 0;
    for (c = 0; c < n_cases; c = c + 1) begin
      ctrl    = cases[c][127:96];
      n_check = cases[c][95:64];
      off     = cases[c][63:32];
      flags   = cases[c][31:0];
      axi_write(A_CTRL, 32'h0);
      repeat (5) @(posedge clk);
      while (regs[rp][63:32] !== 32'hFFFFFFFF) begin
        axi_write(regs[rp][43:32], regs[rp][31:0]);
        rp = rp + 1;
      end
      rp = rp + 1;
      axi_write(A_CTRL, ctrl | SEL);
      arm_cyc = cyc;
      axi_write(A_CTRL, ctrl | SEL | ARM);
      st = 0;
      while (!st[0]) axi_read(A_STATUS, st);

      if (flags[1]) begin
        // run-in: the start frequencies play while armed; find runin[0], compare 50 beats
        repeat (80) @(posedge clk);
        found = -1;
        for (j = arm_cyc; j < cyc - 50 && found < 0; j = j + 1)
          if (hist[j % HIST] === runin[0]) found = j;
        if (found < 0) begin
          errors = errors + 1; $display("ERROR case %0d: run-in output not found", c);
        end else begin
          bad = 0;
          for (j = 0; j < 50; j = j + 1)
            if (hist[(found + j) % HIST] !== runin[j]) begin
              if (bad == 0) report_beat(j, runin[j], hist[(found + j) % HIST]);
              bad = bad + 1;
            end
          if (bad) begin errors = errors + 1; $display("ERROR case %0d: run-in, %0d beats differ", c, bad); end
          else $display("  case %0d: run-in matches the start frequencies (50 beats)", c);
        end
      end

      repeat (flags[15:8]) @(posedge clk);
      trig_cyc = -1;
      if (flags[0]) begin
        @(negedge clk) ext_trigger = 1'b1;
        repeat (4) @(negedge clk);
        ext_trigger = 1'b0;
      end else begin
        axi_write(A_CTRL, ctrl | SEL | ARM | SWT);
        axi_write(A_CTRL, ctrl | SEL | ARM);
      end
      while (trig_cyc < 0) @(posedge clk);
      t0 = trig_cyc;
      repeat (n_check + 60) @(posedge clk);

      if (latency < 0) begin
        for (j = 0; j < 40 && latency < 0; j = j + 1)
          if (hist[(t0 + j) % HIST] === exp[off]) latency = j;
        $display("  trigger-to-output delay: %0d clock cycles", latency);
        if (latency < 0) begin errors = errors + 1; $display("ERROR case %0d: first beat not found", c); latency = 0; end
      end
      bad = 0;
      for (j = 0; j < n_check; j = j + 1)
        if (hist[(t0 + latency + j) % HIST] !== exp[off + j]) begin
          if (bad == 0) report_beat(j, exp[off + j], hist[(t0 + latency + j) % HIST]);
          bad = bad + 1;
        end
      axi_read(A_STATUS, st);
      if (bad) begin
        errors = errors + 1;
        $display("ERROR case %0d: %0d of %0d beats differ", c, bad, n_check);
        found = -1;
        for (j = 0; j < 40 && found < 0; j = j + 1)
          if (hist[(t0 + j) % HIST] === exp[off]) found = j;
        $display("    (first beat seen %0d cycles after the trigger)", found);
      end else
        $display("  case %0d: %0d beats sample-exact (%s trigger, delay %0d), status 0x%02X", c,
                 n_check, flags[0] ? "external" : "software", flags[15:8], st[7:0]);
      // status after the run: stop -> done, hold -> holding, loop / repeat -> running
      if (ctrl[4:3] == 2'd0 && !st[2]) begin errors = errors + 1; $display("ERROR case %0d: not done", c); end
      if (ctrl[4:3] == 2'd1 && !st[3]) begin errors = errors + 1; $display("ERROR case %0d: not holding", c); end
      if (ctrl[4:3] >= 2'd2 && !st[1]) begin errors = errors + 1; $display("ERROR case %0d: not running", c); end
      if (st[4]) begin errors = errors + 1; $display("ERROR case %0d: stall", c); end
      if (!st[5]) begin errors = errors + 1; $display("ERROR case %0d: not selected", c); end
    end

    // register read-back (last case's period) and pass-through
    axi_read(A_PERIOD, rd);
    $display("  PERIOD reads back %0d", rd);
    axi_write(A_CTRL, 32'h0);
    seq_status = 32'h0001_0022;
    for (j = 0; j < 20; j = j + 1) begin
      @(negedge clk);
      for (k = 0; k < 16; k = k + 1) s_tdata[32*k +: 32] = $random;
      @(posedge clk); #0.1;
      if (m_tdata !== s_tdata) begin
        errors = errors + 1;
        if (j < 3) $display("ERROR: pass-through beat %0d differs", j);
      end
    end
    if (run_status !== 32'h0001_0022) begin
      errors = errors + 1; $display("ERROR: run_status 0x%08X while the generator is idle", run_status);
    end
    $display("  pass-through and status word checked");

    if (errors == 0) $display("PASS tb_SerrodyneGen: %0d cases", n_cases);
    else $display("FAIL tb_SerrodyneGen: %0d errors", errors);
    $finish;
  end

  initial begin
    #2000000;
    $display("FAIL tb_SerrodyneGen: timeout");
    $finish;
  end
endmodule
