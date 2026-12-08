import io
import time
from pathlib import Path

import requests
from PIL import Image
from selenium import webdriver
from selenium.webdriver.common.by import By


def get_images_from_google(wd, query, delay, max_images):
    def scroll_down():
        wd.execute_script("window.scrollTo(0, document.body.scrollHeight);")
        time.sleep(delay)

    url = f"https://www.google.com/search?q={query}&tbm=isch"
    wd.get(url)

    image_urls = set()
    skips = 0

    while len(image_urls) + skips < max_images:
        scroll_down()

        thumbnails = wd.find_elements(By.CLASS_NAME, "Q4LuWd")

        for img in thumbnails[len(image_urls) + skips:max_images]:
            try:
                img.click()
                time.sleep(delay)
            except Exception:
                continue

            images = wd.find_elements(By.CLASS_NAME, "n3VNCb")
            for image in images:
                src = image.get_attribute("src")
                if src in image_urls:
                    max_images += 1
                    skips += 1
                    break
                if src and "http" in src:
                    image_urls.add(src)
                    print(f"Found {len(image_urls)}")

    return image_urls


def download_image(download_path, url, file_name):
    try:
        image_content = requests.get(url, timeout=15).content
        image = Image.open(io.BytesIO(image_content))
        file_path = Path(download_path) / file_name
        image.save(file_path, "JPEG")
        print(f"Saved {file_path}")
    except Exception as e:
        print(f"FAILED - {e}")


def main(query="", max_images=6, download_dir="imgs/"):
    Path(download_dir).mkdir(parents=True, exist_ok=True)
    wd = webdriver.Chrome()  # Selenium Manager resolves the driver automatically
    try:
        urls = get_images_from_google(wd, query, delay=1, max_images=max_images)
        for i, url in enumerate(urls):
            download_image(download_dir, url, f"{i}.jpg")
    finally:
        wd.quit()


if __name__ == "__main__":
    main(query="nature", max_images=6)
