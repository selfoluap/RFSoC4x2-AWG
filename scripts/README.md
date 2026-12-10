This folder contains helper scripts that I used during development.

| File                 | Description                                                                   |
| -------------------- | ----------------------------------------------------------------------------- |
| install.sh           | Installs the firmware package and delivers notebooks with `pynq get-notebooks` |
| install_backend_service.sh | Installs and starts the backend (`python -m backend`) as a systemd service |
| prepare_env.sh       | Becomes root and loads the PYNQ and XRT environment on the board               |
| install_tailscale.sh | Script to install Tailscale on RFSoC for remote access                        |
| hw_adc4_test.py      | Board test: four-input ADC capture and the serrodyne repeat mode (`run_tests.sh overlays_adc4 adc4`) |
| hw_mts_test.py       | Board test: DAC A / DAC B alignment after every multi-tile sync              |

The board tests run on the board from `~xilinx/awg-test` and write their results to
`results/<test>/<stamp>/` there. They need the loopback cables DAC A -> ADC A, DAC B -> ADC B.
Their shared helper (`hwtest.py`), the runner (`run_tests.sh`) and the other board tests are not
in the repository yet.
