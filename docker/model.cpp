#include <vector>
#include <algorithm>
#include <opencv2/opencv.hpp>

// Représente l'architecture du MLP, importée depuis le fichier texte
//
// Exemple :
// double couche1_poid_par_neuronne_par_entree[out][in] = {
//     {poids neuron 0 pour l'entrée 0, ..., poids neuron 0 pour l'entrée 783},
//     ...
//     {poids neuron 63 pour l'entrée 1, ..., poids neuron 63 pour l'entrée 783},
// };
// double couche1_biais_par_neuronne[out] = {
//     biais neuron 0,
//     biais neuron 2,
//     ...
//     biais neuron 63,
// };

// double couche2_poid_par_neuronne_par_entree[out][in] = {
//     {poids neuron 0 pour l'entrée 0, ..., poids neuron 0 pour l'entrée 63},
//     ...
//     {poids neuron 9 pour l'entrée 0, ..., poids neuron 9 pour l'entrée 63},
// };
// double couche2_biais_par_neuronne[out] = {
//     biais neuron 1,
//     biais neuron 2,
//     ...
//     biais neuron 63,
// };

class Model {
public:
    // Couche 1
    std::vector<std::vector<double>> couche1_poid_par_neuronne_par_entree;
    std::vector<double> couche1_biais_par_neuronne;

    // Couche 2
    std::vector<std::vector<double>> couche2_poid_par_neuronne_par_entree;
    std::vector<double> couche2_biais_par_neuronne;

    int taille_entree;
    int taille_cachee;
    int taille_sortie;

    // Initialiser le modèle en spécifiant la taille des tableaux
    Model(int taille_entree, int taille_cachee, int taille_sortie): 
        taille_entree(taille_entree),
        taille_cachee(taille_cachee),
        taille_sortie(taille_sortie)
    {
        couche1_poid_par_neuronne_par_entree = std::vector<std::vector<double>>(
            taille_cachee, 
            std::vector<double>(taille_entree)
        );

        couche1_biais_par_neuronne = std::vector<double>(taille_cachee);

        couche2_poid_par_neuronne_par_entree = std::vector<std::vector<double>>(
            taille_sortie, 
            std::vector<double>(taille_cachee)
        );

        couche2_biais_par_neuronne = std::vector<double>(taille_sortie);
    }

    // Image 28x28, valeur entre 0 et 1 (0 = noir, 1 = blanc)
    // Retourne le tableau des scores par numéro (index = le numéro)
    std::vector<double> inferer_chiffres(const cv::Mat& image)
    {
        // 1. Calcul de l'entrée (mettre bout à bout chaque ligne de pixel de l'image)
        std::vector<double> entree(taille_entree);

        // Source: https://vovkos.github.io/doxyrest-showcase/opencv/sphinx_rtd_theme/class_cv_Mat.html
        // "If you need to process a whole row of a 2D array, the most efficient way is to get the pointer to the row first, and then just use the plain C operator [] :"
        for(int i = 0; i < image.rows; i++)
        {
            const unsigned char* row = image.ptr<unsigned char>(i);
            for(int j = 0; j < image.cols; j++) {
                // La valeur est stockée de 0 à 255, petit produit en croix des familles.
                entree[i * image.cols + j] = row[j] / 255.0;
            }
        }
        
        // 2. Calculer la couche cachée (valeur de sortie de chaque neuronne)
        std::vector<double> couche_cachee(taille_cachee);

        for(int neuronne_i = 0; neuronne_i < taille_cachee; neuronne_i++) 
        {
            double biais = couche1_biais_par_neuronne[neuronne_i];

            double somme_ponderee = biais;
            
            for(int entree_i = 0; entree_i < taille_entree; entree_i++) {
                double poids = couche1_poid_par_neuronne_par_entree[neuronne_i][entree_i];
                
                double valeur = entree[entree_i];

                somme_ponderee += poids*valeur;
            }

            couche_cachee[neuronne_i] = ReLU(somme_ponderee);
        }

        // 3. Calculer la couche de sortie
        std::vector<double> sortie(taille_sortie);

        for(int neuronne_i = 0; neuronne_i < taille_sortie; neuronne_i++) 
        {
            double biais = couche2_biais_par_neuronne[neuronne_i];

            double somme_ponderee = biais;
            
            for(int cachee_i = 0; cachee_i < taille_cachee; cachee_i++) {
                double poids = couche2_poid_par_neuronne_par_entree[neuronne_i][cachee_i];
                
                double valeur = couche_cachee[cachee_i];

                somme_ponderee += poids*valeur;
            }

            sortie[neuronne_i] = somme_ponderee;
        }

        return sortie;
    }

private:
    double ReLU(double valeur)
    {
        return std::max(valeur, 0.);
    }
};