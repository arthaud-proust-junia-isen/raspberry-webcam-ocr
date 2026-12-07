#include <iostream>
#include <string>
#include <vector>
#include <opencv2/opencv.hpp>

#include "model.cpp"


int main(int argc, char** argv)
{
    if (argc < 3) {
        std::cout << "Utilisation : " << argv[0] << " <chemin_weights.txt> <chemin_image>" << std::endl;
        return 1;
    }

    std::string chemin_modele = argv[1];
    std::string chemin_image = argv[2];


    // charger le  MLP depuis le fichier weights.txt
    Model modele(chemin_modele);

    
    // charger l'image en niveau de gris
    cv::Mat image = cv::imread(chemin_image, cv::IMREAD_GRAYSCALE);
    if (image.empty()) {
        std::cerr << "Erreur : impossible d'ouvrir l'image " << chemin_image << std::endl;
        return 1;
    }

    // inverser les couleurs pour avoir un chiffre blanc sur un fond noir
    if (cv::mean(image)[0] > 127.0) {
        image = 255 - image;
    }

    // redimensionné en 28x28
    if (image.rows != 28 || image.cols != 28) {
        cv::resize(image, image, cv::Size(28, 28));
    }

    // Inférence
    std::vector<double> scores = modele.inferer_chiffres(image);


    // trouver le chiffre avec le score le plus élevé
    int chiffre_predit = 0;
    double meilleur_score = scores[0];


    for (int chiffre = 0; chiffre < 10; chiffre++) {
        std::cout << "Chiffre " << chiffre << " : " << scores[chiffre] << std::endl;

        if (scores[chiffre] > meilleur_score) {
            meilleur_score = scores[chiffre];
            chiffre_predit = chiffre;
        }
    }

    std::cout << "=> Chiffre predit : " << chiffre_predit << std::endl;

    return 0;
}
