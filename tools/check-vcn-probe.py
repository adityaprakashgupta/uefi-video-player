#!/usr/bin/env python3
"""Check a player log for a complete AMD VCN stage-2 probe."""

import re
import sys
from pathlib import Path


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: check-vcn-probe.py HDA37.LOG", file=sys.stderr)
        return 2
    text = Path(sys.argv[1]).read_text(errors="replace")
    required = {
        "probe start": r"vcn-probe start mode=stage2-smupower",
        "Cezanne iGPU": r"vcn-probe gpu [0-9a-f]{2}:[0-9a-f]{2}\.0 1002:1638",
        "RX 6500M dGPU": r"vcn-probe gpu [0-9a-f]{2}:[0-9a-f]{2}\.0 1002:743f",
        "VCN discovery": r"vcn-probe ip hw_id=12 name=VCN .*version=2\.2\.0 bases=\[ 0x7800 0x7e00",
        "MP1 discovery": r"vcn-probe ip hw_id=1 name=MP1/SMU .*version=12\.0\.1",
        "PSP status": r"vcn-probe psp mp0_c2pmsg33=0x80000000 ready_bit31=true",
        "VCN before": r"vcn-probe vcn before-powerup .*status=",
        "SMU version": r"vcn-probe smu GetSmuVersion resp=0x1 ",
        "SMU power up": r"vcn-probe smu PowerUpVcn resp=0x1 ",
        "VCN after powerup": r"vcn-probe vcn after-powerup .*dec_ring_rptr=",
        "SMU power down": r"vcn-probe smu PowerDownVcn resp=0x1 ",
        "stage2 done": r"vcn-probe stage2 done ",
        "probe done": r"vcn-probe done amd_display_functions=",
    }
    failed = [name for name, pattern in required.items() if not re.search(pattern, text)]
    for line in text.splitlines():
        if line.startswith("vcn-probe "):
            print(line)
    if failed:
        print("FAIL missing: " + ", ".join(failed), file=sys.stderr)
        return 1
    print("PASS VCN stage-2 SMU power probe is complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
