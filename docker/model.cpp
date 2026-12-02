#include <vector>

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

    // Initialiser le modèle en spécifiant la taille des tableaux
    Model(int taille_entree, int taille_cachee, int taille_sortie) {
        couche1_poid_par_neuronne_par_entree =
            std::vector<std::vector<double>>(hidden, std::vector<double>(taille_entree));

        couche1_biais_par_neuronne =
            std::vector<double>(taille_cachee);

        couche2_poid_par_neuronne_par_entree =
            std::vector<std::vector<double>>(output, std::vector<double>(taille_cachee));

        couche2_biais_par_neuronne =
            std::vector<double>(taille_sortie);
    }
};