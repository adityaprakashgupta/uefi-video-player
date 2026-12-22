#!/usr/bin/env python3
"""Check a player log for a complete read-only AMD VCN probe."""

import re
import sys
from pathlib import Path


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: check-vcn-probe.py HDA37.LOG", file=sys.stderr)
        return 2
    text = Path(sys.argv[1]).read_text(errors="replace")
    required = {
        "probe start": r"vcn-probe start mode=read-only",
        "Cezanne iGPU": r"vcn-probe gpu [0-9a-f]{2}:[0-9a-f]{2}\.0 1002:1638",
        "RX 6500M dGPU": r"vcn-probe gpu [0-9a-f]{2}:[0-9a-f]{2}\.0 1002:743f",
        "BAR lines": r"vcn-probe bar5 ",
        "IP discovery": r"vcn-probe mmio .*ip_discovery_version=",
        "PSP status": r"vcn-probe psp mp0_c2pmsg33=",
        "SMU guard": r"vcn-probe smu status=base-not-yet-known",
        "probe done": r"vcn-probe done amd_display_functions=",
    }
    failed = [name for name, pattern in required.items() if not re.search(pattern, text)]
    for line in text.splitlines():
        if line.startswith("vcn-probe "):
            print(line)
    if failed:
        print("FAIL missing: " + ", ".join(failed), file=sys.stderr)
        return 1
    print("PASS read-only VCN probe is complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
