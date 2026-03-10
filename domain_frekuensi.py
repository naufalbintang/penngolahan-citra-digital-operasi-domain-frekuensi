import cv2      # Library membaca gambar
import numpy as np # Library komputasi matriks dan Fourier Transform

# 1. MEMBACA GAMBAR (Sebagai Grayscale)
image_path = 'images/lena.jpg'
img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

if img is None:
    print("Gambar tidak ditemukan!")
else:
    # 2. TRANSFORMASI KE DOMAIN FREKUENSI (Fourier Transform)
    # np.fft.fft2 melakukan transformasi Fourier 2 Dimensi pada citra
    f_transform = np.fft.fft2(img)
    
    # Memindahkan komponen frekuensi nol (frekuensi terendah) ke tengah matriks
    # agar lebih mudah divisualisasikan secara visual
    f_shift = np.fft.fftshift(f_transform)
    
    # 3. MENGHITUNG MAGNITUDE SPECTRUM (Untuk divisualisasikan)
    # Karena hasil FFT adalah bilangan kompleks, kita hitung nilai absolutnya.
    # Ditambah rumus logaritmik agar rentang warnanya bisa dilihat oleh mata manusia.
    magnitude_spectrum = 20 * np.log(np.abs(f_shift))
    
    # 4. MENYIMPAN HASIL GAMBAR DOMAIN FREKUENSI
    output_path = 'images/lena_frekuensi.jpg'
    cv2.imwrite(output_path, magnitude_spectrum)
    print(f"Transformasi domain frekuensi selesai! Disimpan di: {output_path}")