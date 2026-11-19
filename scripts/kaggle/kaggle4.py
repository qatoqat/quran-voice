# Kaggle CLI forced onto IPv4 (this host's IPv6 route blackholes and Python does not fall back fast).
import socket, sys
_orig = socket.getaddrinfo
socket.getaddrinfo = lambda *a, **k: [r for r in _orig(*a, **k) if r[0] == socket.AF_INET]
from kaggle.cli import main
sys.exit(main())
