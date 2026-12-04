# -------------------------------------------------------------------------------------------------
# SPDX-License-Identifier: MIT
#
# add_serrodyne - inserts the serrodyne ramp generator (SerrodyneGen) behind the on-chip-memory
# player of both DAC channels. See SERRODYNE_GENERATOR.md.
#
# Run on the open block design after add_sequencer, add_adc_capture and add_ddr4_player
# (create_project does this when RFSOC_AWG_SRDG=1, which needs RFSOC_AWG_SEQ=1).
#
#   DACRAMstreamer_0/axis -> SerrodyneGen_0 -> whatever the player drove before
#                            (DDR4Player_0/s_axis, or the clock converter without DDR4)
#
# The register file runs on the 307.2 MHz player clock and hangs off internalRAM_interconnect,
# which already crosses from the PS clock for the waveform memories, so the generator has a
# single clock and needs no CDC constraints. The ADC capture's "DAC start" triggers move to the
# generators' run_status: the sequencer status with the generator's `running` ORed into bit 1.
# -------------------------------------------------------------------------------------------------

proc srdg_insert { hier } {
  set src [get_bd_intf_pins $hier/DACRAMstreamer_0/axis]
  set net [get_bd_intf_nets -of_objects $src]
  set dst {}
  foreach pin [get_bd_intf_pins -of_objects $net] {
    if {[get_property PATH $pin] ne [get_property PATH $src]} { lappend dst $pin }
  }
  if {[llength $dst] != 1} {
    error "add_serrodyne: $hier: the player output drives [llength $dst] pins, expected 1"
  }
  delete_bd_objs $net

  set gen [create_bd_cell -type module -reference SerrodyneGen $hier/SerrodyneGen_0]
  connect_bd_intf_net $src [get_bd_intf_pins $hier/SerrodyneGen_0/s_axis]
  connect_bd_intf_net [get_bd_intf_pins $hier/SerrodyneGen_0/m_axis] [lindex $dst 0]
  connect_bd_net [get_bd_pins $hier/axis_clk]      [get_bd_pins $hier/SerrodyneGen_0/axis_clk]
  connect_bd_net [get_bd_pins $hier/s_axi_aresetn] [get_bd_pins $hier/SerrodyneGen_0/axis_aresetn]
  connect_bd_net [get_bd_pins $hier/ext_trigger]   [get_bd_pins $hier/SerrodyneGen_0/ext_trigger]
  connect_bd_net [get_bd_pins $hier/DACRAMstreamer_0/seq_status] \
    [get_bd_pins $hier/SerrodyneGen_0/seq_status_in]

  create_bd_pin -dir O -from 31 -to 0 $hier/run_status
  connect_bd_net [get_bd_pins $hier/SerrodyneGen_0/run_status] [get_bd_pins $hier/run_status]
  create_bd_intf_pin -mode Slave -vlnv xilinx.com:interface:aximm_rtl:1.0 $hier/S_AXI_SRDG
  connect_bd_intf_net [get_bd_intf_pins $hier/S_AXI_SRDG] [get_bd_intf_pins $hier/SerrodyneGen_0/s_axi]
}

proc add_serrodyne {} {
  current_bd_instance /

  srdg_insert hier_dac_play
  srdg_insert hier_dac2_play

  # ADC capture: "DAC0 start" / "DAC2 start" now also fire for the generators
  if {[llength [get_bd_cells -quiet adc_capture_0]]} {
    foreach {hier pin} {hier_dac_play dac0_status hier_dac2_play dac2_status} {
      set p [get_bd_pins adc_capture_0/$pin]
      set n [get_bd_nets -quiet -of_objects $p]
      if {[llength $n]} { disconnect_bd_net $n $p }
      connect_bd_net [get_bd_pins $hier/run_status] $p
    }
  }

  # registers: two more masters on internalRAM_interconnect, in the 307.2 MHz domain
  set ic [get_bd_cells internalRAM_interconnect]
  set index [get_property CONFIG.NUM_MI $ic]
  set_property CONFIG.NUM_MI [expr {$index + 2}] $ic
  set ps [get_bd_addr_spaces zynq_ultra_ps_e_0/Data]
  set offset 0xB0280000                 ;# after the ADC capture memory (0xB0200000, 512 KiB)
  foreach hier {hier_dac_play hier_dac2_play} {
    set port [format "M%02d" $index]
    connect_bd_intf_net [get_bd_intf_pins internalRAM_interconnect/${port}_AXI] \
      [get_bd_intf_pins $hier/S_AXI_SRDG]
    connect_bd_net [get_bd_pins clocktree/clkRFdiv2] [get_bd_pins internalRAM_interconnect/${port}_ACLK]
    connect_bd_net [get_bd_pins clocktree/egress_aresetn] \
      [get_bd_pins internalRAM_interconnect/${port}_ARESETN]
    assign_bd_address -offset $offset -range 0x00001000 -target_address_space $ps \
      [get_bd_addr_segs $hier/SerrodyneGen_0/s_axi/*] -force
    set offset [format 0x%08X [expr {$offset + 0x1000}]]
    incr index
  }
  assign_bd_address
}
