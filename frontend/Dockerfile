# HAR Frontend — nginx serving static files + API proxy
FROM nginx:alpine
COPY frontend/ /usr/share/nginx/html/
COPY frontend/nginx-k8s.conf /etc/nginx/conf.d/default.conf
