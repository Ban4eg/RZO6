#include <opencv2/opencv.hpp>
#include <iostream>

int main() {
    setlocale(LC_ALL, "ru");
    cv::CascadeClassifier faceCascade;
    cv::CascadeClassifier eyeCascade;
    cv::CascadeClassifier smileCascade;

    std::string facePath = "G:/из браузера/opencv/sources/data/haarcascades/haarcascade_frontalface_default.xml";
    std::string eyePath = "G:/из браузера/opencv/sources/data/haarcascades/haarcascade_eye.xml";
    std::string smilePath = "G:/из браузера/opencv/sources/data/haarcascades/haarcascade_smile.xml";

    if (!faceCascade.load(facePath)) {
        std::cerr << "Ошибка загрузки каскада лица : " << facePath << "\n";
        return -1;
    }

    if (!eyeCascade.load(eyePath)) {
        std::cerr << "Ошибка загрузки каскада глаз: " << eyePath << "\n";
        return -1;
    }

    if (!smileCascade.load(smilePath)) {
        std::cerr << "Ошибка загрузки каскада улыбки: " << smilePath << "\n";
        return -1;
    }

    cv::VideoCapture cap("face.mp4");
    if (!cap.isOpened()) {
        std::cerr << "Ошибка открытия видеофайла\n";
        return -1;
    }

    double fps = cap.get(cv::CAP_PROP_FPS);
    int frameWidth = cap.get(cv::CAP_PROP_FRAME_WIDTH);
    int frameHeight = cap.get(cv::CAP_PROP_FRAME_HEIGHT);
    int fourcc = cv::VideoWriter::fourcc('M', 'J', 'P', 'G'); 

    std::cout << "Видео загружено: " << frameWidth << "x" << frameHeight
        << ", FPS: " << fps << std::endl;

    cv::VideoWriter outputVideo("output_face.avi", fourcc, fps, cv::Size(frameWidth, frameHeight));

    if (!outputVideo.isOpened()) {
        std::cerr << "Ошибка создания выходного видеофайла\n";
        return -1;
    }

    cv::Mat frame, gray;

    while (cap.read(frame)) {
        if (frame.empty()) break;
        cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
        cv::equalizeHist(gray, gray);
        std::vector<cv::Rect> faces;
        faceCascade.detectMultiScale(gray, faces, 1.1, 5, 0, cv::Size(50, 50), cv::Size(400, 400));

        for (auto& face : faces) {
            cv::rectangle(frame, face, cv::Scalar(0, 255, 0), 2);

            cv::Mat faceROI = gray(face);

            std::vector<cv::Rect> eyes;
            eyeCascade.detectMultiScale(faceROI, eyes, 1.1, 8, 0, cv::Size(15, 15), cv::Size(face.width / 2, face.height / 2));

            for (auto& eye : eyes) {
                if (eye.y + eye.height < face.height * 0.65) {
                    cv::Point eyeCenter(face.x + eye.x + eye.width / 2,
                        face.y + eye.y + eye.height / 2);
                    int eyeRadius = std::min(eye.width, eye.height) / 2;
                    cv::circle(frame, eyeCenter, eyeRadius, cv::Scalar(255, 0, 0), 2);
                }
            }

            cv::Mat smileROI = faceROI(cv::Rect(0, face.height * 0.5, face.width, face.height * 0.5));
            std::vector<cv::Rect> smiles;
            smileCascade.detectMultiScale(smileROI, smiles, 1.1, 5, 0, cv::Size(15, 8), cv::Size(face.width, face.height / 2));

            for (auto& smile : smiles) {
                cv::Rect smilePos(face.x + smile.x, face.y + face.height * 0.5 + smile.y,
                    smile.width, smile.height);
                cv::rectangle(frame, smilePos, cv::Scalar(0, 0, 255), 2);
            }
        }

        outputVideo.write(frame);
        cv::imshow("Детекция лица, глаз и улыбки", frame);
        if (cv::waitKey(30) == 27) break;
    }
    cap.release();
    outputVideo.release();
    cv::destroyAllWindows();

    std::cout << "Видео сохранено как output_face.avi" << std::endl;

    return 0;
}