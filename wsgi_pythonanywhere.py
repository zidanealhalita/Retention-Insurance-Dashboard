# ----------------------------------------------------------------------------
# File WSGI untuk PythonAnywhere
# Disusun oleh: Muhammad Zidane Alhalita
#
# Cara pakai: di tab "Web" PythonAnywhere, klik link "WSGI configuration file",
# HAPUS seluruh isinya, lalu tempel isi file ini. Ganti YOUR_USERNAME dengan
# username PythonAnywhere Anda, lalu klik "Reload".
# ----------------------------------------------------------------------------
import os
import sys

# Folder proyek hasil unzip (sesuaikan username dan nama folder bila berbeda)
project_home = "/home/YOUR_USERNAME/retention_dashboard"

if project_home not in sys.path:
    sys.path.insert(0, project_home)
os.chdir(project_home)

# `server` adalah aplikasi Flask di dalam Dash (lihat app.py)
from app import server as application  # noqa: E402
