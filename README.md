Sun'iy intellekt asoslari - 18-mavzu
Mavzu: PCA yordamida Iris ma'lumotlari o'lchamini kamaytirish
Bajardi: Eraliyev Behruzbek Muxammadali o'g'li
Guruh: 073-24

Qisqacha mazmuni:
Bu ishda scikit-learn ichidagi Iris gullari dataseti (150 ta gul, 4 ta ustun) olinib, StandardScaler orqali bir xil shkalaga keltirildi. Keyin PCA yordamida 4 o'lchamdan 2 o'lchamga (PC1 va PC2) tushirildi va matplotlib kutubxonasida grafik chizildi.

Birinchi ikkita komponenta jami ma'lumotning 95.81% qismini saqlab qoldi (PC1: 72.96%, PC2: 22.85%).

Ishga tushirish uchun:
pip install numpy pandas scikit-learn matplotlib
python iris_pca.py

Dastur ishlagandan keyin papkada iris_dataset.csv jadvali, pca_natija.png va dispersiya_grafik.png grafiklari paydo bo'ladi.
