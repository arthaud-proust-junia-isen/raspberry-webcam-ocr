/**
 * Pi 5 Camera Stream Passthrough
 * Reçoit flux H264, renvoie vers client
 */
#include <opencv2/opencv.hpp>
#include <iostream>
#include <chrono>
#include <csignal>
#include <atomic>

std::atomic<bool> running(true);
void sigHandler(int) { running = false; }

// class Model {
// public:
//     double couche1_poid_par_neuronne_par_entree[out][in] = {
//         {poids neuron 0 pour l'entrée 0,.., poid neuron 0 pour l'entrée 783},
//         ...
//         {poids neuron 63 pour l'entrée 1,.., poid neuron 63 pour l'entrée 783},
//     };
//     double couche1_biais_par_neuronne[out] = {
//         biais neuron 0,
//         biais neuron 2,
//         ...
//         biais neuron 63,
//     };
    
//     double couche2_poid_par_neuronne_par_entree[out][in] = {
//         {poids neuron 0 pour l'entrée 0,.., poid neuron 0 pour l'entrée 63},
//         ...
//         {poids neuron 9 pour l'entrée 0,.., poid neuron 9 pour l'entrée 63},
//     };
//     double couche2_biais_par_neuronne[out] = {
//         biais neuron 1,
//         biais neuron 2,
//         ...
//         biais neuron 63,
//     };
// };


int main(int argc, char** argv) {
    signal(SIGINT, sigHandler);
    signal(SIGTERM, sigHandler);

    int inPort = argc > 1 ? std::stoi(argv[1]) : 5000;
    int outPort = argc > 2 ? std::stoi(argv[2]) : 8554;
    int w = argc > 3 ? std::stoi(argv[3]) : 1280;
    int h = argc > 4 ? std::stoi(argv[4]) : 720;

    std::cout << "=== Pi5 Camera ===" << std::endl;
    std::cout << "In:" << inPort << " Out:" << outPort << " " << w << "x" << h << std::endl;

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

    // Type explicite du time_point
    std::chrono::steady_clock::time_point t0 =
        std::chrono::steady_clock::now();

    while (running && cap.read(frame)) {
        if (frame.empty()) continue;

        // === TRAITEMENT OPENCV ICI ===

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

