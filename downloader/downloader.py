# -*- coding: utf-8 -*-
import os
import re
import io
import time
import logging
import torch
import queue
import threading
import undetected_chromedriver as uc
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import TimeoutException, NoSuchElementException, StaleElementReferenceException
from PIL import Image
from transformers import VisionEncoderDecoderModel, TrOCRProcessor
from tqdm import tqdm
import shutil
import tempfile

from .config import BASE_URL, DOWNLOADS_DIR, MAX_CONCURRENT_DOWNLOADS, NUM_FILES_TO_DOWNLOAD, \
    CAPTCHA_MAX_RETRIES, CAPTCHA_REFRESH_WAIT_TIME, WEBDRIVER_WAIT_SHORT, WEBDRIVER_WAIT_ALERT, \
    WEBDRIVER_WAIT_MEDIUM, WEBDRIVER_WAIT_LONG, DOWNLOAD_COMPLETION_TIMEOUT, \
    DOWNLOAD_STABILITY_CHECK_INTERVAL, DOWNLOAD_PROGRESS_CHECK_INTERVAL


class RegMedDownloader:
    """
    A class to manage searching and downloading files from RegMed, using a pool of WebDriver workers.
    """
    def __init__(self):
        self.ocr_processor = None
        self.ocr_model = None
        self.ocr_device = None
        self._load_ocr_model()
        self.download_queue = queue.Queue()
        self.pbar = None
        self.pbar_lock = threading.Lock()
        self.driver_pool = queue.Queue() # Pool for WebDriver instances
        self.driver_pool_lock = threading.Lock() # Lock for driver pool operations
        self.driver_init_lock = threading.Lock()
        self._initialize_driver_pool()

    def _initialize_driver_pool(self):
        """Initializes a pool of WebDriver instances."""
        for _ in range(MAX_CONCURRENT_DOWNLOADS):
            driver = self._initialize_driver()
            self.driver_pool.put(driver)

    def close(self):
        """Shuts down all WebDriver instances in the pool."""
        while not self.driver_pool.empty():
            driver = self.driver_pool.get()
            try:
                driver.quit()
                logging.info(f"Driver {driver} quit successfully.")
            except Exception as e:
                logging.error(f"Error quitting driver {driver}: {e}")
        self._initialize_driver_pool()

    def _load_ocr_model(self):
        """Loads the OCR model into instance variables."""
        if self.ocr_processor is None:
            print("Loading OCR model...")
            try:
                # Try loading from local cache first to speed up subsequent runs
                self.ocr_processor = TrOCRProcessor.from_pretrained("anuashok/ocr-captcha-v3", use_fast=False, local_files_only=True)
                self.ocr_model = VisionEncoderDecoderModel.from_pretrained("anuashok/ocr-captcha-v3", local_files_only=True)
            except OSError:
                print("Model not in cache. Downloading from Hugging Face Hub...")
                self.ocr_processor = TrOCRProcessor.from_pretrained("anuashok/ocr-captcha-v3", use_fast=False)
                self.ocr_model = VisionEncoderDecoderModel.from_pretrained("anuashok/ocr-captcha-v3")

            self.ocr_device = "cuda" if torch.cuda.is_available() else "cpu"
            self.ocr_model.to(self.ocr_device)
            print(f"OCR Model loaded and running on: {self.ocr_device.upper()}")

    def _initialize_driver(self):
        """Initializes and returns a configured Selenium WebDriver."""
        options = uc.ChromeOptions()
        options.add_argument("--headless=new")
        options.add_argument("--no-sandbox")
        options.add_argument("--disable-dev-shm-usage")
        options.add_argument("--disable-extensions")
        options.add_argument("--disable-infobars")
        options.add_argument("--window-size=1920,1080")
        
        with self.driver_init_lock:
            return uc.Chrome(options=options)

    def _solve_captcha(self, driver, pbar, id_folder):
        """Solves the CAPTCHA, updating a tqdm progress bar."""
        for attempt in range(CAPTCHA_MAX_RETRIES):
            with self.pbar_lock:
                pbar.set_description(f"File (ID: {id_folder}) - CAPTCHA Attempt {attempt + 1}")
            
            try:
                captcha_modal = WebDriverWait(driver, WEBDRIVER_WAIT_SHORT).until(EC.visibility_of_element_located((By.ID, "pupCaptcha_PW-1")))
                captcha_image_element = WebDriverWait(captcha_modal, WEBDRIVER_WAIT_SHORT).until(EC.visibility_of_element_located((By.ID, "captchaImage")))
                captcha_input_field = WebDriverWait(captcha_modal, WEBDRIVER_WAIT_SHORT).until(EC.visibility_of_element_located((By.ID, "captchaInput")))
                submit_button = WebDriverWait(captcha_modal, WEBDRIVER_WAIT_SHORT).until(EC.element_to_be_clickable((By.XPATH, ".//button[text()='Подтвердить']")))

                captcha_screenshot = captcha_image_element.screenshot_as_png
                image_for_model = Image.open(io.BytesIO(captcha_screenshot)).convert("RGB")
                
                pixel_values = self.ocr_processor(images=image_for_model, return_tensors="pt").pixel_values.to(self.ocr_device)
                generated_ids = self.ocr_model.generate(pixel_values)
                recognized_text = self.ocr_processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
                
                captcha_input_field.clear()
                captcha_input_field.send_keys(recognized_text)
                submit_button.click()

                try:
                    # Check for "wrong code" alert and retry if it appears
                    WebDriverWait(driver, WEBDRIVER_WAIT_ALERT).until(EC.alert_is_present())
                    alert = driver.switch_to.alert
                    alert.accept()
                    continue 
                except TimeoutException:
                    # If no alert, captcha was successful
                    WebDriverWait(driver, WEBDRIVER_WAIT_SHORT).until(EC.invisibility_of_element_located((By.ID, "pupCaptcha_PW-1")))
                    return True

            except Exception:
                try:
                    refresh_button = driver.find_element(By.XPATH, "//div[@id='captchaBody']/button[contains(text(), '↻')]")
                    driver.execute_script("arguments[0].click();", refresh_button)
                    time.sleep(CAPTCHA_REFRESH_WAIT_TIME)
                except Exception:
                    pass
                continue
        return False

    def _wait_for_download_completion(self, download_dir, timeout=DOWNLOAD_COMPLETION_TIMEOUT):
        """Waits for a download to complete in the specified directory."""
        end_time = time.time() + timeout
        while time.time() < end_time:
            # Check for temporary download files
            is_downloading = any(f.endswith('.crdownload') or f.endswith('.tmp') for f in os.listdir(download_dir))
            if not is_downloading:
                # Find the first PDF file
                for filename in os.listdir(download_dir):
                    if filename.endswith('.pdf'):
                        filepath = os.path.join(download_dir, filename)
                        # Check if file size is stable
                        last_size = os.path.getsize(filepath)
                        time.sleep(DOWNLOAD_STABILITY_CHECK_INTERVAL) # Wait a moment to see if the file is still being written
                        if os.path.getsize(filepath) == last_size:
                            return filepath
            time.sleep(DOWNLOAD_PROGRESS_CHECK_INTERVAL)
        raise TimeoutException(f"Download did not complete within {timeout} seconds.")

    def _search_and_collect_links(self, driver, search_query):
        """Navigates, searches, and collects download links."""
        main_page_url = f"{BASE_URL}/Register/EAEU_SmPC"
        driver.get(main_page_url)
        WebDriverWait(driver, WEBDRIVER_WAIT_LONG).until(EC.presence_of_element_located((By.ID, "gvEAEU_SmPC_DXMainTable")))
        
        search_input = WebDriverWait(driver, WEBDRIVER_WAIT_SHORT).until(EC.presence_of_element_located((By.ID, "txtSearch_I")))
        search_input.clear()
        search_input.send_keys(search_query.capitalize())
        search_button = WebDriverWait(driver, 10).until(EC.element_to_be_clickable((By.ID, "btnSearch")))
        search_button.click()
        
        try:
            WebDriverWait(driver, WEBDRIVER_WAIT_LONG).until(
                EC.text_to_be_present_in_element((By.XPATH, "//*[starts-with(@id, 'gvEAEU_SmPC_DXDataRow')][1]//td[1]"), search_query.capitalize())
            )
        except TimeoutException:
             print(f"Search for '{search_query}' did not return any matching results.")

        matched_downloads = []
        all_rows = driver.find_elements(By.XPATH, "//*[starts-with(@id, 'gvEAEU_SmPC_DXDataRow')]")
        
        for row in all_rows:
            try:
                mnn_cell = row.find_element(By.XPATH, ".//td[1]")
                mnn_text = mnn_cell.text.strip()
                mnn_substances = [s.strip() for s in re.split(r'[;+]', mnn_text)]

                if len(mnn_substances) == 1 and mnn_substances[0].lower() == search_query.lower():
                    download_span = row.find_element(By.XPATH, ".//td[8]//span[contains(@onclick, 'ShowDocList')]")
                    onclick_attr = download_span.get_attribute("onclick")
                    match = re.search(r'ShowDocList\((\d+),(\d+)\)', onclick_attr)
                    if match:
                        id_folder, id_card_type = match.groups()
                        matched_downloads.append((id_folder, id_card_type))
                if len(matched_downloads) >= NUM_FILES_TO_DOWNLOAD:
                    break
            except (NoSuchElementException, StaleElementReferenceException):
                continue
        return matched_downloads

    def _download_worker(self):
        """Worker thread that processes download tasks from the queue."""
        driver = None # Initialize driver to None
        try:
            # Acquire a driver from the pool. This will block until a driver is available.
            driver = self.driver_pool.get()
            logging.info(f"Worker acquired driver: {driver}")

            while True: # Loop to process multiple tasks with the same driver
                id_folder, id_card_type = None, None # Initialize to None
                try:
                    # Get task from download queue, with a timeout to allow graceful exit if queue is empty
                    id_folder, id_card_type = self.download_queue.get(timeout=1)
                except queue.Empty:
                    # No more tasks in the queue, break the loop and return the driver to the pool
                    break

                with tempfile.TemporaryDirectory() as temp_dir:
                    # Set download path for this specific task dynamically on the acquired driver
                    driver.execute_cdp_cmd('Page.setDownloadBehavior', {
                        'behavior': 'allow',
                        'downloadPath': temp_dir
                    })
                    try:
                        # --- EXISTING DOWNLOAD LOGIC ---
                        # For the download worker, the driver should navigate to the base URL and then execute the script
                        driver.get(f"{BASE_URL}/Register/EAEU_SmPC")
                        driver.execute_script(f"ShowDocList({id_folder}, {id_card_type});")

                        if not self._solve_captcha(driver, self.pbar, id_folder):
                            with self.pbar_lock:
                                self.pbar.set_description(f"File (ID: {id_folder}) - CAPTCHA Failed")
                            self.download_queue.task_done()
                            continue

                        with self.pbar_lock:
                            self.pbar.set_description(f"File (ID: {id_folder}) - Downloading")

                        dialog_popup = WebDriverWait(driver, WEBDRIVER_WAIT_MEDIUM).until(EC.visibility_of_element_located((By.ID, "pupLoadSmPC_PW-1")))
                        pdf_link_span = WebDriverWait(dialog_popup, WEBDRIVER_WAIT_SHORT).until(EC.presence_of_element_located((By.XPATH, ".//span[contains(@onclick, 'fnLoadDocFilefromDA')]")))
                        driver.execute_script("arguments[0].click();", pdf_link_span)
                        
                        downloaded_file_path = self._wait_for_download_completion(temp_dir)

                        name, ext = os.path.splitext(os.path.basename(downloaded_file_path))
                        new_filename = f"{name.strip()}_{id_folder}{ext}"
                        destination_path = os.path.join(DOWNLOADS_DIR, new_filename)
                        if os.path.exists(destination_path):
                            os.remove(destination_path)
                        shutil.move(downloaded_file_path, destination_path)
                        
                        with self.pbar_lock:
                            self.pbar.update(1)
                            self.pbar.set_description(f"File (ID: {id_folder}) - Downloaded")

                    except Exception as e:
                        with self.pbar_lock:
                            self.pbar.set_description(f"File (ID: {id_folder}) - Error")
                        logging.error(f"Error processing item {id_folder}: {e}")
                    finally:
                        self.download_queue.task_done()
        except Exception as e:
            logging.error(f"Major error in download worker, driver might be unusable: {e}")
            # If the driver itself caused a major issue, it might be broken.
            # We don't put it back in the pool, and it will be implicitly handled when the pool is shut down
            # or if a replacement mechanism is added later.
            if driver:
                try:
                    driver.quit()
                except Exception as quit_e:
                    logging.error(f"Error quitting broken driver: {quit_e}")
                driver = None # Mark as quit
        finally:
            if driver:
                # Always put the driver back into the pool if it's still active.
                self.driver_pool.put(driver)
                logging.info(f"Worker released driver: {driver}")

    def run_search(self, search_query):
        """Orchestrates the search and concurrent download process for a given query."""
        print(f"\nSearching for '{search_query}'...")
        search_driver = None
        try:
            search_driver = self.driver_pool.get() # Acquire driver from pool
            with tempfile.TemporaryDirectory() as temp_dir:
                search_driver.execute_cdp_cmd('Page.setDownloadBehavior', {
                    'behavior': 'allow',
                    'downloadPath': temp_dir
                })
                download_links = self._search_and_collect_links(search_driver, search_query)
        finally:
            if search_driver:
                self.driver_pool.put(search_driver) # Return driver to pool

        if not download_links:
            print(f"No matching download links found for '{search_query}'.")
            return
            
        for link in download_links:
            self.download_queue.put(link)

        self.pbar = tqdm(total=len(download_links), desc="Downloading files", unit="file")
        
        threads = []
        for _ in range(min(MAX_CONCURRENT_DOWNLOADS, len(download_links))):
            thread = threading.Thread(target=self._download_worker)
            thread.start()
            threads.append(thread)
            
        for thread in threads:
            thread.join()
            
        self.pbar.close()
        print(f"\nAll download tasks for '{search_query}' completed.")
