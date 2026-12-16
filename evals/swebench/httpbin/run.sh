#!/bin/bash
# gthread workers keep connections alive, which the requests suite's keep-alive tests need.
G="/opt/miniconda3/bin/gunicorn -w 4 -k gthread --threads 8 --timeout 120 --keep-alive 5 --access-logfile - httpbin:app"
$G -b 0.0.0.0:443 --certfile /certs/server.pem --keyfile /certs/server.key &
exec $G -b 0.0.0.0:80
