# Program the V80 over JTAG with a PDI (Vivado or Vivado Lab hardware manager, batch mode).
#
#   vivado_lab -mode batch -nojournal -nolog -source board/setup/program_jtag.tcl \
#       -tclargs PDI [TARGET [HW_SERVER_URL]]
#
# TARGET selects the card's JTAG target by a part of its name, for example its serial number. With
# more than one V80 on the hardware server it is required. HW_SERVER_URL defaults to
# localhost:3121; hw_server is started if none runs there.
set pdi [lindex $argv 0]
set wanted [lindex $argv 1]
set url [expr {[llength $argv] > 2 ? [lindex $argv 2] : "localhost:3121"}]
open_hw_manager
connect_hw_server -url $url
set cards {}
foreach target [get_hw_targets] {
    if {$wanted ne "" && [string first $wanted $target] < 0} { continue }
    if {[catch {open_hw_target $target}]} { continue }
    if {[llength [get_hw_devices -quiet xcv80*]] > 0} { lappend cards $target }
    close_hw_target
}
if {[llength $cards] != 1} {
    puts "ERROR: [llength $cards] V80 cards found on JTAG, expected one: $cards"
    if {[llength $cards] > 1} { puts "ERROR: name the card: add a part of its target name after the PDI" }
    exit 1
}
open_hw_target [lindex $cards 0]
set device [lindex [get_hw_devices xcv80*] 0]
current_hw_device $device
set_property PROGRAM.FILE $pdi $device
program_hw_devices $device
puts "programmed $device with $pdi"
close_hw_target
disconnect_hw_server
close_hw_manager
