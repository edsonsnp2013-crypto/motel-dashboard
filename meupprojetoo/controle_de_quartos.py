import cv2
import numpy as np
import pytesseract
import mss
import mss.tools
from flask import Flask, jsonify
import os

app = Flask(__name__)

# Configuração do Tesseract embutido ou instalado
# Substitua o caminho se instalou em outro local
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

def captura_tela():
    with mss.mss() as sct:
        monitor = sct.monitors[1]  # tela principal
        screenshot = sct.grab(monitor)
        img = np.array(screenshot)
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        return img

def detectar_quartos(img):
    quartos = {}
    
    # Converte para HSV para facilitar detecção de cores
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # Máscaras de cor (ajuste se necessário)
    mask_red = cv2.inRange(hsv, (0, 50, 50), (10, 255, 255))
    mask_green = cv2.inRange(hsv, (40, 40, 40), (80, 255, 255))
    mask_brown = cv2.inRange(hsv, (10, 100, 20), (20, 255, 200))

    # Junta todas para encontrar quadrados
    mask_all = mask_red | mask_green | mask_brown

    # Encontra contornos
    contours, _ = cv2.findContours(mask_all, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)

        if w > 40 and h > 30:  # tamanho mínimo para descartar ruído
            recorte = img[y:y+h, x:x+w]

            # Detectar cor média do quadrado
            cor_media = recorte.mean(axis=0).mean(axis=0)
            b, g, r = cor_media

            if r > g and r > b:
                status = "ocupado"
            elif g > r and g > b:
                status = "livre"
            else:
                status = "limpeza"

            # OCR para ler o texto dentro do quadrado
            texto = pytesseract.image_to_string(recorte, config="--psm 7").strip()
            if texto:
                quartos[texto] = status

    return quartos

@app.route("/status")
def status_quartos():
    img = captura_tela()
    quartos = detectar_quartos(img)
    return jsonify(quartos)

if __name__ == "__main__":
    print("Servidor rodando em http://localhost:5000/status")
    app.run(host="0.0.0.0", port=5000)
