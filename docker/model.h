#ifndef MODEL
#define MODEL

class Model {
public:
    std::vector<std::vector<double>> couche1_poid_par_neuronne_par_entree;
    std::vector<double> couche1_biais_par_neuronne;

    std::vector<std::vector<double>> couche2_poid_par_neuronne_par_entree;
    std::vector<double> couche2_biais_par_neuronne;

    std::vector<double> inferer_chiffres(const cv::Mat& image);
};

#endif