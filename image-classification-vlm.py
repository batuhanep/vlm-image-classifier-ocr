import os
import base64
import json
import re
from pathlib import Path
from typing import List, Dict, Any
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util import Retry
from dotenv import load_dotenv

# Ortam değişkenleri
load_dotenv()

class VisionAnalyticsPipeline:
    """VLM (Vision-Language Model) kullanarak görsellerden metin okuma (OCR)
    ve genel kategorizasyon (Image Classification) yapan jenerik analiz motoru.
    """
    
    API_KEY: str = os.getenv("OPENROUTER_API_KEY", "")
    API_URL: str = "https://openrouter.ai/api/v1/chat/completions"
    MODEL_NAME: str = "qwen/qwen-2-vl-72b-instruct"
    ALLOWED_EXTENSIONS: set = {".jpg", ".jpeg", ".png", ".webp"}
    MAX_WORKERS: int = 5  

    # Computer vision prompt
    SYSTEM_PROMPT: str = """You are a professional visual AI analysis system.  
You must examine the images provided to you, read the text inside them, and determine the main category/class of the image.
You must strictly provide the output only in the following JSON format. Do not add any additional explanations or markdown blocks next to it.

{
  "extracted_text": "All text read from the image",
  "image_class": "The general class the image belongs to (e.g.: Document, Landscape, Object, Graphic, Portrait, etc.)"
}"""

    def __init__(self, input_dir: str, output_path: str):
        self.input_dir = Path(input_dir)
        self.output_path = Path(output_path)
        
        # Fail-fast: API key
        if not self.API_KEY:
            raise ValueError("Kritik Hata: 'OPENROUTER_API_KEY' ortam değişkeni bulunamadı.")
        
        self.session = requests.Session()
        retries = Retry(total=3, backoff_factor=1, status_forcelist=[502, 503, 504])
        self.session.mount("https://", HTTPAdapter(max_retries=retries))
        
        self.headers = {
            "Authorization": f"Bearer {self.API_KEY}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://localhost",
            "X-Title": "Generic Image Classification Vision Pipeline"
        }

    def _encode_image(self, image_path: Path) -> str:
        """Görseli okuyarak Base64 formatına dönüştürür."""
        with open(image_path, "rb") as img_file:
            return base64.b64encode(img_file.read()).decode("utf-8")

    def _clean_response(self, raw_text: str) -> Dict[str, Any]:
        """Model çıktısındaki JSON bloğunu izole ederek Python sözlüğüne çevirir."""
        try:
            json_match = re.search(r"\{.*\}", raw_text, re.DOTALL)
            return json.loads(json_match.group(0)) if json_match else json.loads(raw_text)
        except Exception:
            return {"extracted_text": "Ayrıştırma Hatası", "image_class": "Unclassified"}

    def _process_single_image(self, img_path: Path) -> Dict[str, Any]:
        """Tek bir görsel için API çağrısını ve veri dönüşümünü yönetir."""
        try:
            base64_image = self._encode_image(img_path)
            mime_type = "image/png" if img_path.suffix.lower() == ".png" else "image/jpeg"
            
            payload = {
                "model": self.MODEL_NAME,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": self.SYSTEM_PROMPT},
                            {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{base64_image}"}}
                        ]
                    }
                ],
                "temperature": 0.0,
                "max_tokens": 1000
            }

            response = self.session.post(self.API_URL, headers=self.headers, json=payload, timeout=45)
            
            if response.status_code == 200:
                raw_content = response.json()["choices"][0]["message"]["content"]
                result = self._clean_response(raw_content)
                
                return {
                    "Görsel Adı": img_path.name,
                    "Görsel Sınıfı": result.get("image_class", "Unclassified"),
                    "Okunan Metin": result.get("extracted_text", "")
                }
            else:
                return {
                    "Görsel Adı": img_path.name, 
                    "Görsel Sınıfı": f"API Hata: {response.status_code}", 
                    "Okunan Metin": ""
                }
                
        except Exception as e:
            return {
                "Görsel Adı": img_path.name, 
                "Görsel Sınıfı": f"Sistem Hatası: {str(e)}", 
                "Okunan Metin": ""
            }

    def run(self) -> None:
        """Belirtilen dizindeki görselleri tarar ve sonuçları Excel raporuna dönüştürür."""
        if not self.input_dir.exists():
            raise FileNotFoundError(f"Girdi dizini bulunamadı: {self.input_dir}")

        image_tasks = [f for f in self.input_dir.iterdir() if f.suffix.lower() in self.ALLOWED_EXTENSIONS]
        print(f"Genel sınıflandırma promptu ile {len(image_tasks)} adet görsel işleniyor...\n")

        processed_rows: List[Dict[str, Any]] = []

        with ThreadPoolExecutor(max_workers=self.MAX_WORKERS) as executor:
            future_to_img = {executor.submit(self._process_single_image, img): img for img in image_tasks}
            
            for index, future in enumerate(as_completed(future_to_img), 1):
                img_path = future_to_img[future]
                try:
                    row_data = future.result()
                    processed_rows.append(row_data)
                    print(f"İşlendi ({index}/{len(image_tasks)}): {img_path.name}")
                except Exception as e:
                    print(f"İşlem Hatası ({img_path.name}): {str(e)}")

        # dataframe
        df = pd.DataFrame(processed_rows)
        df.to_excel(self.output_path, index=False, engine="openpyxl")
        print(f"\nAnaliz raporu başarıyla üretildi: {self.output_path}")

if __name__ == "__main__":
    BASE_DIR = Path(__file__).resolve().parent
    INPUT_DIR = BASE_DIR / "images"
    OUTPUT_FILE = BASE_DIR / "vlm_analytics_report.xlsx"

    pipeline = VisionAnalyticsPipeline(input_dir=INPUT_DIR, output_path=OUTPUT_FILE)
    pipeline.run()