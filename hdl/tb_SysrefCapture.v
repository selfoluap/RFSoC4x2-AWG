`timescale 1ps / 1ps
// tb_SysrefCapture - every SYSREF edge must reach user_sysref (and user_sysref_adc) the same
// number of rf_clk cycles after it, with rf_clk = 5 x pl_clk and adc_clk = rf_clk / 2, edges
// aligned as from the MMCM.
module tb_SysrefCapture;
  localparam integer RF_HALF = 814;              // 614.4 MHz
  reg rf_clk = 1'b0, pl_clk = 1'b0, adc_clk = 1'b0, sysref = 1'b0;
  wire user_sysref, user_sysref_adc;
  integer rf_count = 0, errors = 0, latency = -1, pulses = 0, rise_at = 0, adc_latency = -1, adc_pulses = 0;
  reg prev = 1'b0, prev_adc = 1'b0;

  SysrefCapture dut (.pl_clk(pl_clk), .sysref_in(sysref), .rf_clk(rf_clk), .adc_clk(adc_clk),
                    .user_sysref(user_sysref), .user_sysref_adc(user_sysref_adc));

  always #RF_HALF rf_clk = ~rf_clk;
  always @(posedge rf_clk) begin                 // pl_clk = rf_clk / 5, rising together
    rf_count <= rf_count + 1;
    adc_clk  <= ~adc_clk;
    if (rf_count % 5 == 0) pl_clk <= 1'b1;
    if (rf_count % 5 == 2) pl_clk <= 1'b0;
  end

  // SYSREF from the clock chip: changes just after a pl_clk edge, 7.68 MHz (16 pl_clk periods)
  always @(posedge pl_clk) begin
    #200;
    sysref <= ((rf_count / 5) % 16) < 8;
    if (!sysref && ((rf_count / 5) % 16) < 8) rise_at = rf_count;
  end

  always @(posedge rf_clk) begin
    prev <= user_sysref;
    if (user_sysref && !prev) begin
      pulses = pulses + 1;
      if (latency < 0) latency = rf_count - rise_at;
      else if (rf_count - rise_at != latency) begin
        errors = errors + 1;
        $display("ERROR: edge %0d reached user_sysref after %0d rf_clk cycles, first one after %0d",
                 pulses, rf_count - rise_at, latency);
      end
    end
  end

  always @(posedge rf_clk) begin
    prev_adc <= user_sysref_adc;
    if (user_sysref_adc && !prev_adc) begin
      adc_pulses = adc_pulses + 1;
      if (adc_latency < 0) adc_latency = rf_count - rise_at;
      else if (rf_count - rise_at != adc_latency) begin
        errors = errors + 1;
        $display("ERROR: ADC edge %0d after %0d rf_clk cycles, first one after %0d",
                 adc_pulses, rf_count - rise_at, adc_latency);
      end
    end
  end

  initial begin
    #2000000;
    if (pulses < 10 || adc_pulses < 10) begin
      errors = errors + 1; $display("ERROR: only %0d / %0d SYSREF edges seen", pulses, adc_pulses);
    end
    if (errors == 0)
      $display("PASS: sysref capture, %0d edges, fixed latency %0d (DAC) and %0d (ADC) rf_clk cycles",
               pulses, latency, adc_latency);
    else $display("FAIL: %0d errors", errors);
    $finish;
  end
endmodule
