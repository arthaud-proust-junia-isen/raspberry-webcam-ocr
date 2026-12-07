/**
 * Pi 5 Camera Stream Passthrough
 * Reçoit flux H264, renvoie vers client
 */
#include <opencv2/opencv.hpp>
#include <iostream>
#include <chrono>
#include <cmath>
#include <csignal>
#include <atomic>
#include "model.cpp"

std::atomic<bool> running(true);
void sigHandler(int) { running = false; }


int main(int argc, char** argv) {
    signal(SIGINT, sigHandler);
    signal(SIGTERM, sigHandler);

    int inPort = argc > 1 ? std::stoi(argv[1]) : 5000;
    int outPort = argc > 2 ? std::stoi(argv[2]) : 8554;
    int w = argc > 3 ? std::stoi(argv[3]) : 1280;
    int h = argc > 4 ? std::stoi(argv[4]) : 720;
    std::string cheminModele = argc > 5 ? argv[5] : "weights.txt";


    std::cout << "=== Pi5 Camera ===" << std::endl;
    std::cout << "In:" << inPort << " Out:" << outPort << " " << w << "x" << h << std::endl;


    // charger le modèle MLP
    Model modele(cheminModele);
    std::cout << "Modele charge : " << cheminModele << std::endl;

    std::string capPipe = 
        "tcpclientsrc host=127.0.0.1 port=" + std::to_string(inPort) + " ! "
        "h264parse ! avdec_h264 ! videoconvert ! video/x-raw,format=BGR ! "
        "appsink drop=1 sync=0";

    std::string outPipe = 
        "appsrc ! videoconvert ! video/x-raw,format=I420 ! "
        "x264enc tune=zerolatency speed-preset=ultrafast bitrate=4000 key-int-max=15 ! "
        "video/x-h264,profile=baseline ! h264parse config-interval=1 ! "
        "mpegtsmux ! tcpserversink host=0.0.0.0 port=" + std::to_string(outPort);


    cv::VideoCapture cap(capPipe, cv::CAP_GSTREAMER);
    if (!cap.isOpened()) { std::cerr << "Erreur: input" << std::endl; return 1; }

    cv::VideoWriter writer(outPipe, cv::CAP_GSTREAMER, 0, 60, cv::Size(w, h), true);
    if (!writer.isOpened()) { std::cerr << "Erreur: output" << std::endl; return 1; }

    cv::Mat frame;
    int count = 0;
    int dernierChiffre = -1;


    // type explicite du time_point
    std::chrono::steady_clock::time_point t0 =
        std::chrono::steady_clock::now();

    while (running && cap.read(frame)) {
        if (frame.empty()) continue;

        // === TRAITEMENT OPENCV ICI ===


        // zone carrée au centre de l'image pour mettre le chiffre 
        int tailleZone = 300;
        int zoneX = (frame.cols - tailleZone) / 2;
        int zoneY = (frame.rows - tailleZone) / 2; 
        cv::Rect rectangleZone(zoneX, zoneY, tailleZone, tailleZone);
        cv::Mat zone = frame(rectangleZone);

        // dessiner le cadre sur la vidéo pour guider  
        cv::rectangle(frame, rectangleZone, cv::Scalar(0, 255, 0), 2);


        // Passer la zone en niveau de gris et mettre du flou
        cv::Mat gris;
        cv::cvtColor(zone, gris, cv::COLOR_BGR2GRAY);
        cv::GaussianBlur(gris, gris, cv::Size(5, 5), 0); 

        // inverser : papier blanc donc fond noir et chiffre en blanc
        cv::Mat binaire;
        cv::threshold(gris, binaire, 0, 255, cv::THRESH_BINARY_INV | cv::THRESH_OTSU);

        //  chercher le plus grand contour dans la zone (le chiffre)
        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(binaire, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);


        int indexPlusGrand = -1;
        double aireMax = 0.0; 

        for (size_t i = 0; i < contours.size(); i++) {
            double aire = cv::contourArea(contours[i]);
            if (aire > aireMax) {
                aireMax = aire;
                indexPlusGrand = i;
            }
        }

        //si un chiffre est détecté (pas trop petit et pas toute la zone) alors préparer l'image 28x28  
        if (indexPlusGrand != -1 && aireMax > 200.0 && aireMax < (tailleZone * tailleZone * 0.8)) {
            cv::Rect boite = cv::boundingRect(contours[indexPlusGrand]);
            cv::Mat chiffre = binaire(boite);


            // placer le chiffre au centre d'un carré noir avec une marge
            int cote = std::max(boite.width, boite.height);
            int marge = cote / 4;
            int tailleCarre = cote + 2 * marge;

            cv::Mat carre = cv::Mat::zeros(tailleCarre, tailleCarre, CV_8UC1);
            int decalageX = (tailleCarre - boite.width) / 2;
            int decalageY = (tailleCarre - boite.height) / 2;
            chiffre.copyTo(carre(cv::Rect(decalageX, decalageY, boite.width, boite.height)));


            //Redimensionner en 28x28 pour le MLP 
            cv::Mat image28x28;
            cv::resize(carre, image28x28, cv::Size(28, 28), 0, 0, cv::INTER_AREA);

            // dessiner un rectangle bleu autour du chiffre détecté
            cv::Rect boiteSurFrame(zoneX + boite.x, zoneY + boite.y, boite.width, boite.height);
            cv::rectangle(frame, boiteSurFrame, cv::Scalar(255, 0, 0), 2);

            // Inférence avec le MLP
            std::vector<double> scores = modele.inferer_chiffres(image28x28);

    
            // trouver le chiffre avec le plus grand score
            int chiffrePredit = 0;
            double meilleurScore = scores[0];

            for (int i = 1; i < 10; i++) {
                if (scores[i] > meilleurScore) {
                    meilleurScore = scores[i];
                    chiffrePredit = i;
                }
            }


            // Calculer la confiance (entre 0 et 1) 
            double sommeExp = 0.0;
            for (int i = 0; i < 10; i++) {
                sommeExp += std::exp(scores[i] - meilleurScore);
            }
            double confiance = std::exp(scores[chiffrePredit] - meilleurScore) / sommeExp;


            // garder le résultat  si le modèle est assez confiant
            double seuilConfiance = 0.75;
            if (confiance >= seuilConfiance) {
                int pourcentage = static_cast<int>(confiance * 100.0);

                //  afficher en console uniquement quand le chiffre change
                if (chiffrePredit != dernierChiffre) {
                    std::cout << "Chiffre detecte : " << chiffrePredit << " (" << pourcentage << "%)" << std::endl;
                    dernierChiffre = chiffrePredit;
                }

                // afficher le chiffre et sa confiance au dessus du cadre 
                std::string texte = std::to_string(chiffrePredit) + " (" + std::to_string(pourcentage) + "%)";
                cv::putText(frame, texte, cv::Point(zoneX, zoneY - 15),
                            cv::FONT_HERSHEY_SIMPLEX, 1.5, cv::Scalar(0, 255, 0), 3);
            }
    

            // affiche un aperçu de l'image 28x28 en haut à gauche (voir ce que voit le MLP)
            cv::Mat apercuGris;
            cv::resize(image28x28, apercuGris, cv::Size(112, 112), 0, 0, cv::INTER_NEAREST);
            cv::Mat apercuCouleur;
            cv::cvtColor(apercuGris, apercuCouleur, cv::COLOR_GRAY2BGR);
            apercuCouleur.copyTo(frame(cv::Rect(20, 20, 112, 112)));

        }

        writer.write(frame); 
        count++;


        std::chrono::steady_clock::time_point now =
            std::chrono::steady_clock::now();

        std::chrono::duration<double> dt = now - t0;

    
        if (dt.count() >= 1.0) {
            std::cout << "FPS: "
                      << static_cast<int>(count / dt.count())
                      << std::endl;

            count = 0;

            t0 = now;
        }
    }


    return 0;
}

