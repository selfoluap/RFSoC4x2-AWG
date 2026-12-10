// -------------------------------------------------------------------------------------------------
// SPDX-License-Identifier: MIT
//
// AnalogTrigger - activity detector on one ADC input, used as a trigger source.
//
// Looks at every 16-sample word (3.26 ns) of the selected ADC stream:
//
//   mode 0  envelope: any |sample| >= threshold     (RF burst present; works for any carrier)
//   mode 1  rising:   any  sample  >= threshold     (signed level)
//   mode 2  falling:  any  sample  <= threshold     (signed level)
//
// `active` goes high with the first word that meets the "on" threshold. It stays high while
// words keep meeting the "off" threshold (hysteresis) and drops after `release` consecutive
// words that do not. `release` bridges the zero crossings of a slow carrier: use at least one
// carrier period. The rising edge of `active` is the trigger event.
//
// The detection delay is fixed: 3 clock cycles from the word to `active`.
//
//   ctrl     [0] enable   [2:1] ADC input select   [4:3] mode   [5] clear peak and event count
//   thr      [15:0] on threshold   [31:16] off threshold   (ADC counts; signed in modes 1, 2)
//   release  [15:0] words below the off threshold before `active` drops
//   status   [0] active   [15:1] largest |sample| seen since the last clear (0..32767)
//            [31:16] trigger events since the last clear (wraps)
//
// The ADC inputs of the RFSoC 4x2 are AC-coupled, so a slow level does not reach the detector.
// -------------------------------------------------------------------------------------------------
`timescale 1ns / 1ps

module AnalogTrigger (
  input  wire         clk,
  input  wire         aresetn,
  input  wire [255:0] d0, d1, d2, d3,
  input  wire         v0, v1, v2, v3,
  input  wire [31:0]  ctrl,
  input  wire [31:0]  thr,
  input  wire [31:0]  release_words,
  output reg          active = 1'b0,
  output wire [31:0]  status
);

  (* ASYNC_REG = "TRUE" *) reg en_1 = 1'b0, en_2 = 1'b0;
  (* ASYNC_REG = "TRUE" *) reg clr_1 = 1'b0, clr_2 = 1'b0;

  wire [1:0]         mode    = ctrl[4:3];
  wire [15:0]        thr_on  = thr[15:0];
  wire [15:0]        thr_off = thr[31:16];

  // ------------------------------------------------------------ stage 0: input select
  reg [255:0] d_r = 256'd0;
  reg         v_r = 1'b0;

  // ------------------------------------------------------------ stage 1: per-sample compare
  reg         on_r = 1'b0, off_r = 1'b0, v1_r = 1'b0;
  reg [14:0]  pk4 [0:3];                 // largest |sample| of each group of four
  // Per-sample magnitude and compares as plain wires. (Was an always @(*) block writing shared
  // temporaries, which simulators may schedule differently: xsim gave different results with
  // and without -debug.)
  wire [14:0] mag     [0:15];
  wire [15:0] hit_on, hit_off;
  function [14:0] max2;
    input [14:0] a, b;
    begin max2 = (a > b) ? a : b; end
  endfunction
  genvar gi;
  generate
    for (gi = 0; gi < 16; gi = gi + 1) begin : g_cmp
      wire signed [15:0] sv = d_r[16*gi +: 16];
      // |s| saturated to 15 bits (-32768 becomes 32767)
      wire [14:0] mv = sv[15] ? ((sv == -16'sd32768) ? 15'h7FFF : (~sv[14:0] + 15'd1)) : sv[14:0];
      assign mag[gi]     = mv;
      assign hit_on[gi]  = (mode == 2'd0) ? ({1'b0, mv} >= thr_on)
                         : (mode == 2'd1) ? (sv >= $signed(thr_on))
                         :                  (sv <= $signed(thr_on));
      assign hit_off[gi] = (mode == 2'd0) ? ({1'b0, mv} >= thr_off)
                         : (mode == 2'd1) ? (sv >= $signed(thr_off))
                         :                  (sv <= $signed(thr_off));
    end
  endgenerate
  // ------------------------------------------------------------ stage 2: state
  reg [15:0] rel_cnt = 16'd0;
  reg [15:0] events  = 16'd0;
  reg [14:0] peak    = 15'd0;
  reg [14:0] pk_word = 15'd0;
  reg        v2_r    = 1'b0;

  always @(posedge clk) begin
    en_1  <= ctrl[0];  en_2  <= en_1;
    clr_1 <= ctrl[5];  clr_2 <= clr_1;

    case (ctrl[2:1])
      2'd0:    begin d_r <= d0; v_r <= v0; end
      2'd1:    begin d_r <= d1; v_r <= v1; end
      2'd2:    begin d_r <= d2; v_r <= v2; end
      default: begin d_r <= d3; v_r <= v3; end
    endcase

    on_r  <= |hit_on;
    off_r <= |hit_off;
    v1_r  <= v_r;
    // unrolled: xsim with -debug off left pk4 at x when this was a for loop
    pk4[0] <= max2(max2(mag[0],  mag[1]),  max2(mag[2],  mag[3]));
    pk4[1] <= max2(max2(mag[4],  mag[5]),  max2(mag[6],  mag[7]));
    pk4[2] <= max2(max2(mag[8],  mag[9]),  max2(mag[10], mag[11]));
    pk4[3] <= max2(max2(mag[12], mag[13]), max2(mag[14], mag[15]));

    pk_word <= max2(max2(pk4[0], pk4[1]), max2(pk4[2], pk4[3]));
    v2_r    <= v1_r;

    if (clr_2) begin
      peak   <= 15'd0;
      events <= 16'd0;
    end else begin
      if (v2_r && pk_word > peak)
        peak <= pk_word;
      if (en_2 && v1_r && on_r && !active)
        events <= events + 16'd1;
    end

    if (!aresetn || !en_2) begin
      active  <= 1'b0;
      rel_cnt <= 16'd0;
    end else if (v1_r) begin
      if (on_r) begin
        active  <= 1'b1;
        rel_cnt <= release_words[15:0];
      end else if (active) begin
        if (off_r)
          rel_cnt <= release_words[15:0];
        else if (rel_cnt == 16'd0)
          active <= 1'b0;
        else
          rel_cnt <= rel_cnt - 16'd1;
      end
    end
  end

  assign status = {events, peak, active};

endmodule
