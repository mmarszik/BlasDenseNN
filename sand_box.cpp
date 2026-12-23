#include <iostream>
#include <vector>
#include <cblas.h> // Główny plik nagłówkowy OpenBLAS

#include "sand_box.h"

void test0() {

    // Mnożenie dwóch macierzy 2x2: C = A * B
    // Macierz A = [[1, 2], [3, 4]]
    // Macierz B = [[5, 6], [7, 8]]
    std::vector<double> A = {
        1.0, 2.0, 3.0,
        3.0, 4.0, 5.0
    };
    std::vector<double> B = {
        6.0, 7.0,
        8.0, 9.0,
        3.0, 5.0
    };
    std::vector<double> C = {
        0.0, 0.0,
        0.0, 0.0
    };

    int M = 2; // Liczba wierszy A i C
    int N = 2; // Liczba kolumn B i C
    int K = 3; // Liczba kolumn A i wierszy B

    // Wywołanie funkcji mnożenia macierzy (double precision)
    cblas_dgemm(
        CblasRowMajor, // Układ danych w pamięci (wierszami - standard w C/C++)
        CblasNoTrans,  // Nie transponuj macierzy A
        CblasNoTrans,  // Nie transponuj macierzy B
        M, N, K,
        1.0,           // Skalar alpha
        A.data(), K,   // Macierz A oraz jej rozmiar wiodący (liczba kolumn dla RowMajor)
        B.data(), N,   // Macierz B oraz jej rozmiar wiodący
        0.0,           // Skalar beta
        C.data(), N    // Macierz wynikowa C oraz jej rozmiar wiodący
    );

    // Wyświetlenie wyniku (oczekiwane: [[19, 22], [43, 50]])
    std::cout << "Wynik C:\n";
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            std::cout << C[i * N + j] << " ";
        }
        std::cout << "\n";
    }

}
