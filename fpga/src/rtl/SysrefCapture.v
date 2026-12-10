`timescale 1ns / 1ps
// SysrefCapture - PL SYSREF for the RF data converter's multi-tile sync (PG269, "PL SYSREF").
//
// PL_SYSREF is captured in the input pad by PL_CLK (122.88 MHz), then re-registered by the DAC
// fabric clock rf_clk (614.4 MHz) for user_sysref_dac. The ADC fabric clock adc_clk (307.2 MHz,
// rf_clk / 2) takes it from the rf_clk register, not from the pad register: PL_CLK -> adc_clk is
// a 2.5:1 transfer whose tightest edge pair is only 1.628 ns apart, while rf_clk -> adc_clk is a
// short 2:1 transfer between outputs of the same MMCM. The clock wizard uses phase alignment
// (bd_bd.tcl), so the fabric clocks line up with PL_CLK in every process corner. All clocks are
// related and Vivado times every transfer like a synchronous path: a SYSREF edge always reaches
// the converters on the same fabric clock cycle.
//
// It replaces an xpm_cdc_single, whose own constraints made the PL_CLK -> rf_clk transfer a
// false path. The edge could then land on either of two rf_clk cycles, and the DAC tiles ended
// up 16 samples (one rf_clk cycle) apart after most syncs, although MTS reported equal latency.

module SysrefCapture (
  input  wire pl_clk,
  input  wire sysref_in,
  input  wire rf_clk,
  input  wire adc_clk,
  output reg  user_sysref = 1'b0,        // to user_sysref_dac
  output reg  user_sysref_adc = 1'b0     // to user_sysref_adc (bitstreams with the ADC path)
);

  (* IOB = "TRUE" *) reg sysref_pl = 1'b0;
  reg sysref_rf = 1'b0;
  reg sysref_adc = 1'b0;

  always @(posedge pl_clk)
    sysref_pl <= sysref_in;

  always @(posedge rf_clk) begin
    sysref_rf   <= sysref_pl;
    user_sysref <= sysref_rf;            // close to the converter; see bd.xdc
  end

  always @(posedge adc_clk) begin
    sysref_adc      <= sysref_rf;        // rf_clk -> adc_clk, 2:1 related
    user_sysref_adc <= sysref_adc;       // close to the converter; see bd.xdc
  end

endmodule
