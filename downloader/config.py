import os
import json
import logging
from dotenv import load_dotenv

# --- CONFIGURATION ---

# Load public configuration from JSON file
config_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config.json")
with open(config_path, 'r') as config_file:
    config = json.load(config_file)

BASE_URL = config.get("BASE_URL", "https://lk.regmed.ru")
MAX_CONCURRENT_DOWNLOADS = int(config.get("MAX_CONCURRENT_DOWNLOADS", 3))
NUM_FILES_TO_DOWNLOAD = int(config.get("NUM_FILES_TO_DOWNLOAD", 3))

# Load private/environment-specific configuration
load_dotenv()

DOWNLOADS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "downloads")

# WebDriver and CAPTCHA specific configurations
CAPTCHA_MAX_RETRIES = int(os.getenv("CAPTCHA_MAX_RETRIES", 10))
CAPTCHA_REFRESH_WAIT_TIME = float(os.getenv("CAPTCHA_REFRESH_WAIT_TIME", 1.0))
WEBDRIVER_WAIT_SHORT = int(os.getenv("WEBDRIVER_WAIT_SHORT", 10))
WEBDRIVER_WAIT_ALERT = int(os.getenv("WEBDRIVER_WAIT_ALERT", 2))
WEBDRIVER_WAIT_MEDIUM = int(os.getenv("WEBDRIVER_WAIT_MEDIUM", 20))
WEBDRIVER_WAIT_LONG = int(os.getenv("WEBDRIVER_WAIT_LONG", 30))

# Download specific configurations
DOWNLOAD_COMPLETION_TIMEOUT = int(os.getenv("DOWNLOAD_COMPLETION_TIMEOUT", 60))
DOWNLOAD_STABILITY_CHECK_INTERVAL = float(os.getenv("DOWNLOAD_STABILITY_CHECK_INTERVAL", 1.0))
DOWNLOAD_PROGRESS_CHECK_INTERVAL = float(os.getenv("DOWNLOAD_PROGRESS_CHECK_INTERVAL", 0.5))

# --- Suppress verbose logging ---
logging.basicConfig(level=logging.WARNING, format='%(asctime)s - %(levelname)s - %(message)s')
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("undetected_chromedriver").setLevel(logging.ERROR)
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
