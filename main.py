# -*- coding: utf-8 -*-
import os
from downloader.downloader import RegMedDownloader
from downloader.config import DOWNLOADS_DIR

def main(downloader):
    """Main application loop."""
    os.makedirs(DOWNLOADS_DIR, exist_ok=True)
    
    while True:
        search_query = input("Enter substance to search (or 'q' to quit): ")
        
        if search_query.lower() == 'q':
            break
        
        downloader.run_search(search_query)

        
if __name__ == "__main__":
    downloader = RegMedDownloader()
    try:
        main(downloader)
    finally:
        downloader.close()
