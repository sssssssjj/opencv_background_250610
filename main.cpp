
// 배경제거, 관심영역 2개 설정, 변화 감지시 'warning' 표시
#include <opencv2/opencv.hpp>
#include <iostream>
#include <sstream>
#include <vector>
#include <ctime>
#include <iomanip>  // std::put_time

using namespace cv;
using namespace std;

// 마우스 드래그 관련 전역 변수
Rect rois[2];       // 2개의 ROI
int roiIndex = 0;   // 현재 설정 중인 ROI 인덱스
bool isSelecting = false;
Point origin;

// 마우스 콜백 함수 
void mouseCallback(int event, int x, int y, int flags, void* userdata) {
    Mat* frame = static_cast<Mat*>(userdata);
    if (roiIndex >= 2) return; // 최대 2개 ROI

    if (event == EVENT_LBUTTONDOWN) {      // 관심영역 드레그로 설정. 
        isSelecting = true;
        origin = Point(x, y);
        rois[roiIndex] = Rect(x, y, 0, 0);
    }
    else if (event == EVENT_MOUSEMOVE && isSelecting) {
        rois[roiIndex].width = x - origin.x;
        rois[roiIndex].height = y - origin.y;
        Mat temp = frame->clone();
        rectangle(temp, rois[roiIndex], Scalar(255, 0, 0), 2);   // Frame창에 관심영역- 파란색 표시.    
        imshow("Frame", temp);         
    }
    else if (event == EVENT_LBUTTONUP && isSelecting) {
        isSelecting = false;
        rois[roiIndex].width = x - origin.x;
        rois[roiIndex].height = y - origin.y;
        if (rois[roiIndex].width < 0) {
            rois[roiIndex].x += rois[roiIndex].width;
            rois[roiIndex].width *= -1;
        }
        if (rois[roiIndex].height < 0) {
            rois[roiIndex].y += rois[roiIndex].height;
            rois[roiIndex].height *= -1;
        }
        rectangle(*frame, rois[roiIndex], Scalar(255, 0, 0), 2);
        imshow("Frame", *frame);
        roiIndex++;
    }
}

const char* params =
"{ help h         |           | Print usage }"                  //rtsp://admin:kasnet0080!@119.202.201.199:55505/trackID=2
"{ input          | LampOn-0630_55505_trackID=2.mp4 | Path to a video or a sequence of image }"   //
"{ algo           | KNN        | Background subtraction method (KNN, MOG2) }";

int main(int argc, char* argv[])
{
    CommandLineParser parser(argc, argv, params);
    parser.about("Background subtraction with mouse-defined ROI.\n");

    if (parser.has("help")) {
        parser.printMessage();
        return 0;
    }

    Ptr<BackgroundSubtractor> pBackSub = createBackgroundSubtractorMOG2();
    Ptr<BackgroundSubtractor> pBackSub_k = createBackgroundSubtractorKNN();

    VideoCapture capture(parser.get<String>("input"));
    if (!capture.isOpened()) {
        cerr << "Unable to open: " << parser.get<String>("input") << endl;
        return 0;
    }

    Mat frame, fgMask, fgMask_k;

    namedWindow("Frame");
    setMouseCallback("Frame", mouseCallback, &frame);

    // 관심영역 2개가 지정될 때까지 대기
    while (roiIndex < 2) {
        capture >> frame;
        if (frame.empty())
            break;

        imshow("Frame", frame);
        if (waitKey(30) == 13) break; // Enter 키 누르면 ROI 설정 강제 완료
    }

    const int motionThreshold = 500;        // 박스 색깔 변하는 기준값
    vector<int> mog2_values, knn_values, frame_numbers;    // 그래프 그리기 설정
    const int graph_width = 640;
    const int graph_height = 200;
    const int max_value = 1000;

    const int captureThreshold = 500;       // (**캡처) 기준값, ROI 픽셀 변화량
    const int captureFrameGap = 100;  // 중복저장방지- 60프레임 이상 지나야 다시 저장 (약 2초 at 30fps)
    int lastSavedFrame[2] = { -captureFrameGap, -captureFrameGap };  // ROI1, ROI2 저장 프레임 기록

    while (true) {
        capture >> frame;
        if (frame.empty())
            break;

        // 배경 모델 업데이트
        pBackSub->apply(frame, fgMask);
        pBackSub_k->apply(frame, fgMask_k);

        // 프레임 번호 표시
        rectangle(frame, Point(10, 2), Point(100, 20), Scalar(255, 255, 255), -1);
        stringstream ss;
        ss << capture.get(CAP_PROP_POS_FRAMES);
        putText(frame, ss.str(), Point(15, 15), FONT_HERSHEY_SIMPLEX, 0.5, Scalar(0, 0, 0));

        // 표시용 복사본
        Mat fgMask_disp = fgMask.clone();       // MOG
        Mat fgMask_k_disp = fgMask_k.clone();   // KNN
                
        int prev_change_mog2[2] = { 0 }, prev_change_knn[2] = { 0 };   //// 변화량 초기화
        int change_mog2 = 0, change_knn = 0;         // ROI1 변화량 저장용
        int frame_num;

        for (int i = 0; i < 2; ++i) {           // 관심영역ROI 2개 
            if (rois[i].area() <= 0) continue;

            // ROI 추출 
            Mat roi_mog2 = fgMask(rois[i]);
            Mat roi_knn = fgMask_k(rois[i]);

            // foreground 픽셀 변화량 계산 =  흰색(255) 픽셀의 개수, 즉 움직임이 감지된 픽셀 수
            change_mog2 = countNonZero(roi_mog2);
            change_knn = countNonZero(roi_knn);         //MOG2 변화량 (빨간색), KNN 변화량 (파란색)표시

            bool mog2_increased = change_mog2 > prev_change_mog2[i]+50;  // 50 : 변화량
            bool knn_increased = change_knn > prev_change_knn[i]+50;

            int frame_num = static_cast<int>(capture.get(CAP_PROP_POS_FRAMES));

            // (캡처)* 변화량이 튈 때 이미지 저장
            if ((change_mog2 > captureThreshold || change_knn > captureThreshold) &&
                (mog2_increased || knn_increased) &&
                (frame_num - lastSavedFrame[i] >= captureFrameGap)) {

                // 날짜 시간 문자열
                time_t now = time(0);
                tm ltm;
                localtime_s(&ltm, &now);
                stringstream timeStr;
                timeStr << put_time(&ltm, "%Y%m%d_%H%M%S");

                // 파일이름 생성                
                stringstream filename;
                filename << "capture_frame" << frame_num << "_roi" << i + 1 << ".jpg";

                // 팝업창으로 캡처된 화면 보여주기
                //imwrite(filename.str(), frame);  // 전체 프레임 저장
                Mat roi_highlighted = frame.clone();

                //ROI 사각형 및 텍스트 추가
                rectangle(roi_highlighted, rois[i], Scalar(0, 0, 255), 2);  // 빨간색 ROI 강조
                stringstream label;
                label << "[" << i + 1 << "]" << " MOG2: " << change_mog2 << " KNN: " << change_knn;
                putText(roi_highlighted, label.str(), rois[i].tl() + Point(0, -10), FONT_HERSHEY_SIMPLEX, 0.4, Scalar(0, 0, 255), 1);

                imshow("Capture ROI " + to_string(i + 1), roi_highlighted);  //팝업창에 ROI 강조된 화면 보여주기
                waitKey(10);  // 1ms 동안 보여주기 (너무 짧으면 0으로 설정해서 키입력 대기 가능)

                imwrite(filename.str(), roi_highlighted);  //// 저장 (옵션)
                lastSavedFrame[i] = frame_num;   // 저장한 프레임 번호 기록

                cout << "[CAPTURE] " << filename.str() << " saved. "
                    << "(MOG2: " << change_mog2 << ", KNN: " << change_knn << ")" << endl;  //콘솔 로그
            }


            bool motionDetected = (countNonZero(roi_mog2) > motionThreshold ||
                countNonZero(roi_knn) > motionThreshold);
            // 매 프레임마다 이전 값 업데이트
            prev_change_mog2[i] = change_mog2;
            prev_change_knn[i] = change_knn;

            // ROI 표시 색
            Scalar color = motionDetected ? Scalar(0, 0, 255) : Scalar(255, 0, 0); // 빨강 or 파랑
            rectangle(frame, rois[i], color, 2);
            rectangle(fgMask_disp, rois[i], color, 2);
            rectangle(fgMask_k_disp, rois[i], color, 2);

            // Roi박스 위 변화량 표시
            stringstream change_text;
            change_text << "[" << i+1 << "]" << " MOG2: " << change_mog2 << " KNN: " << change_knn;
            putText(frame, change_text.str(), rois[i].tl() + Point(0, -10), FONT_HERSHEY_SIMPLEX, 0.4, color, 1);

            // ROI 변화량 로그 출력
            
            cout << "Frame " << frame_num << " | ROI" << i + 1
                << " MOG2: " << change_mog2
                << " KNN: " << change_knn << std::endl;

        }

        /*// ROI 사각형 표시
        for (int i = 0; i < 2; ++i) {
            if (rois[i].area() > 0) {
                rectangle(frame, rois[i], Scalar(255, 0, 0), 2);
            }
        }*/

        /* roi 배경제거 변화율 그래프 그리기
        static std::vector<int> roi1_values;
        static const int graph_width = 640;
        static const int graph_height = 200;
        static const int max_value = 1000;  // Y축 최대 값 조절
        */
        // 변화량 그래프 업데이트
        mog2_values.push_back(change_mog2);
        knn_values.push_back(change_knn);
        frame_numbers.push_back(frame_num);  // 현재 프레임 번호 저장

        if (mog2_values.size() > graph_width) mog2_values.erase(mog2_values.begin());
        if (knn_values.size() > graph_width) knn_values.erase(knn_values.begin());
        
        // 그래프용 이미지 생성 (흰 배경)
        Mat graph(graph_height, graph_width, CV_8UC3, Scalar(255, 255, 255));

        // 축선 그리기
        line(graph, Point(0, graph_height - 1), Point(graph_width - 1, graph_height - 1), Scalar(200, 200, 200), 1);
        line(graph, Point(0, 0), Point(0, graph_height), Scalar(200, 200, 200), 1);

        
        // MOG2 빨간 선
        for (size_t i = 1; i < mog2_values.size(); ++i) {
            Point pt1(i - 1, graph_height - mog2_values[i - 1] * graph_height / max_value);
            Point pt2(i, graph_height - mog2_values[i] * graph_height / max_value);
            line(graph, pt1, pt2, Scalar(0, 0, 255), 1);
        }
        // KNN 파란 선
        for (size_t i = 1; i < knn_values.size(); ++i) {
            Point pt1(i - 1, graph_height - knn_values[i - 1] * graph_height / max_value);
            Point pt2(i, graph_height - knn_values[i] * graph_height / max_value);
            line(graph, pt1, pt2, Scalar(255, 0, 0), 1);
        }

        putText(graph, "[2] MOG2 (Red), KNN (Blue)", Point(10, 20), FONT_HERSHEY_SIMPLEX, 0.5, Scalar(0, 0, 0), 1);
        imshow("Motion Graph [2]", graph);

        imshow("Frame", frame);
        imshow("FG Mask : MOG2", fgMask);
        imshow("FG Mask : KNN", fgMask_k);

        int keyboard = waitKey(30);
        if (keyboard == 'q' || keyboard == 27)
            break;
    }

    // 배경 이미지 저장
    Mat bgImage, bgImage_k;
    pBackSub->getBackgroundImage(bgImage);
    imwrite("background.jpg", bgImage);
    pBackSub_k->getBackgroundImage(bgImage_k);
    imwrite("background_knn.jpg", bgImage_k);

    return 0;
}


 /* // 배경제거 실습 0610
 #include <opencv2/opencv.hpp>

#include <iostream>
#include <sstream>

using namespace cv;
using namespace std;

const char* params
= "{ help h         |           | Print usage }"
"{ input          | rtsp://admin:kasnet0080!@119.202.201.199:55507/trackID=2 | Path to a video or a sequence of image }"  //rtsp://admin:kasnet0080!@119.202.201.199:55509/trackID=2
"{ algo           | KNN     | Background subtraction method (KNN, MOG2) }";

int main(int argc, char* argv[])     // 배경제거 
{
    CommandLineParser parser(argc, argv, params);
    parser.about("This program shows how to use background subtraction methods provided by "
        " OpenCV. You can process both videos and images.\n");
    if (parser.has("help"))
    {
        //print help information
        parser.printMessage();
    }

    //create Background Subtractor objects, BS 클래스를 사용하여 배경모델 만들기
    Ptr<BackgroundSubtractor> pBackSub;
    Ptr<BackgroundSubtractor> pBackSub_k;
    //if (parser.get<String>("algo") == "MOG2")
    pBackSub = createBackgroundSubtractorMOG2();    //50, 16 (default 500,16,true)
    //else
    pBackSub_k = createBackgroundSubtractorKNN();       //50,1000 (default 500,400,true)

    VideoCapture capture(parser.get<String>("input"));      //rtsp 입력할때 
    // VideoCapture capture(samples::findFile(parser.get<String>("input")));
    if (!capture.isOpened()) {
        //error in opening the video input
        cerr << "Unable to open: " << parser.get<String>("input") << endl;
        return 0;
    }

    Mat frame, fgMask, fgMask_k, fgMask_clean;

    while (true) {
        capture >> frame;
        if (frame.empty())
            break;

        //update the background model, 배경모델 업데이트 
        pBackSub->apply(frame, fgMask);
        pBackSub_k->apply(frame, fgMask_k);
        // 노이즈 제거
        //morphologyEx(fgMask, fgMask_clean, MORPH_OPEN, getStructuringElement(MORPH_ELLIPSE, Size(3, 3)));
        // 그림자 제거
        //threshold(fgMask, fgMask_clean, 128, 255, THRESH_BINARY);

        //get the frame number and write it on the current frame, 현재 프레임 번호 표시 
        rectangle(frame, cv::Point(10, 2), cv::Point(100, 20), cv::Scalar(255, 255, 255), -1);
        stringstream ss;
        ss << capture.get(CAP_PROP_POS_FRAMES);
        string frameNumberString = ss.str();
        putText(frame, frameNumberString.c_str(), cv::Point(15, 15), FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 0));

        //show the current frame and the fg masks , 현재 프레임과 FG 마스크 표시
        imshow("Frame", frame);
        imshow("FG Mask : M0G2", fgMask);
        imshow("FG Mask : KNN", fgMask_k);
        // imshow("FG Mask : MOG2 no shadow MODE", fgMask_clean);

         //get the input from the keyboard
        int keyboard = waitKey(30);
        if (keyboard == 'q' || keyboard == 27)
            break;
    }

    Mat bgImage, bgImage_k;   // 배경이미지 저장 
    pBackSub->getBackgroundImage(bgImage);
    imwrite("background.jpg", bgImage);
    pBackSub_k->getBackgroundImage(bgImage_k);
    imwrite("background_knn.jpg", bgImage_k);

    return 0;
}
 */




/*
int main()
{
    std::string image_path = samples::findFile("YD_55505.jpg");
    Mat img = imread(image_path, IMREAD_COLOR);
    if (img.empty())
    {
        std::cout << "Could not read the image: " << image_path << std::endl;
        return 1;
    }

    imshow("Display window", img);
    int k = waitKey(0); // Wait for a keystroke in the window

    if (k == 's')
    {
        imwrite("starry_night.png", img);
    }

    return 0;
}

/*
int main()
{       
    Mat img;
    img = imread("YD_55505.jpg");

    if (img.empty())
    {
        std::cout << "Could not read the image ! " << std::endl;
        return 1;
    }

    namedWindow("Display");
    imshow("Display", img);
    
    waitKey(); 
   
    return 0;
    
}*/