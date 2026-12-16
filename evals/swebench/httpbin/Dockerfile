# Local httpbin for the psf/requests eval containers (issue 74): plain HTTP on 80, TLS on 443 with the certificate
# that local_httpbin.py generates and mounts at /certs. Built on the requests-3362 eval image because it is already
# on any host that scores SWE-bench Lite (no extra base image to pull); only its base conda Python is used.
FROM sweb.eval.x86_64.psf__requests-3362:latest
USER root
RUN /opt/miniconda3/bin/pip install --no-cache-dir httpbin==0.10.4 gunicorn==27.0.1 flask==3.1.3 werkzeug==3.1.9
COPY run.sh /run.sh
CMD ["/bin/bash", "/run.sh"]
