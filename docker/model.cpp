#include <vector>
#include <algorithm>
#include <fstream>
#include <string>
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
    // couche 1
    std::vector<std::vector<double>> couche1_poid_par_neuronne_par_entree;
    std::vector<double> couche1_biais_par_neuronne;

    // couche 2 
    std::vector<std::vector<double>> couche2_poid_par_neuronne_par_entree;
    std::vector<double> couche2_biais_par_neuronne;

    int taille_entree;
    int taille_cachee;
    int taille_sortie;


    // initialise le modèle avec la taille des tableaux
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


    // initialiser le modèle avec les poids depuis le fichier weights.txt
    Model(const std::string& chemin_fichier)
    {
        std::ifstream fichier(chemin_fichier);
        std::string texte_ignore; 
        int taille_ignoree;


        //Passer l'en-tête du fichier
        fichier >> texte_ignore >> texte_ignore >> texte_ignore >> texte_ignore; // input channels=1 height=28 width=28
        fichier >> texte_ignore;  // flatten
        fichier >> texte_ignore >> texte_ignore >> texte_ignore; // linear in=784 out=64


        //  lire les poids de la couche 1  
        fichier >> texte_ignore >> taille_cachee >> taille_entree;

        couche1_poid_par_neuronne_par_entree = std::vector<std::vector<double>>(
            taille_cachee,
            std::vector<double>(taille_entree)
        );

        for(int neuronne_i = 0; neuronne_i < taille_cachee; neuronne_i++) {
            for(int entree_i = 0; entree_i < taille_entree; entree_i++) {
                fichier >> couche1_poid_par_neuronne_par_entree[neuronne_i][entree_i];
            }
        }


        // lire les biais de la couche 1
        fichier >> texte_ignore >> taille_ignoree;

        couche1_biais_par_neuronne = std::vector<double>(taille_cachee);

        for(int neuronne_i = 0; neuronne_i < taille_cachee; neuronne_i++) {
            fichier >> couche1_biais_par_neuronne[neuronne_i];
        }


        //  passer "relu" et l'en-tête de la couche 2  
        fichier >> texte_ignore;  // relu
        fichier >> texte_ignore >> texte_ignore >> texte_ignore; // linear in=64 out=10

        // lire les poids de la couche 2
        fichier >> texte_ignore >> taille_sortie >> taille_ignoree;

        couche2_poid_par_neuronne_par_entree = std::vector<std::vector<double>>(
            taille_sortie,
            std::vector<double>(taille_cachee)
        );

        for(int neuronne_i = 0; neuronne_i < taille_sortie; neuronne_i++) {
            for(int cachee_i = 0; cachee_i < taille_cachee; cachee_i++) {
                fichier >> couche2_poid_par_neuronne_par_entree[neuronne_i][cachee_i];
            }
        }


        // lire les biais de la couche 2 
        fichier >> texte_ignore >> taille_ignoree;

        couche2_biais_par_neuronne = std::vector<double>(taille_sortie);

        for(int neuronne_i = 0; neuronne_i < taille_sortie; neuronne_i++) {
            fichier >> couche2_biais_par_neuronne[neuronne_i];
        }

    }

    
    // Image 28x28, valeur entre 0 et 1 
    // Retourne le tableau des scores par numéro (index = le numéro)
    std::vector<double> inferer_chiffres(const cv::Mat& image)
    {
        //Calcul de l'entrée (mettre bout à bout chaque ligne de pixel de l'image)
        std::vector<double> entree(taille_entree);

        
        for(int i = 0; i < image.rows; i++)
        {
            const unsigned char* row = image.ptr<unsigned char>(i);
            for(int j = 0; j < image.cols; j++) {
                entree[i * image.cols + j] = row[j] / 255.0;  // La valeur est stockée de 0 à 255
            }

        }
        

        // cacluler la couche cachée (sortie de chaque neuronne)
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


        // Calculer la couche de sortie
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