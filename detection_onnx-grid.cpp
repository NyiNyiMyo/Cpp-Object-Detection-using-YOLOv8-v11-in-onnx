#include <onnxruntime_cxx_api.h>
#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <string>
#include <filesystem>
#include <random>
#include <numeric>
#include <iomanip> // for fixed + setprecision
#include <sstream>

namespace fs = std::filesystem;

// ------------------------
// NMS
// ------------------------
std::pair<std::vector<std::vector<float>>, std::vector<float>> NMS(
    const std::vector<std::vector<float>>& boxes,
    const std::vector<float>& conf_scores,
    float iou_thresh = 0.55f)
{
    std::vector<int> order(boxes.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return conf_scores[a] < conf_scores[b]; });

    std::vector<std::vector<float>> keep;
    std::vector<float> keep_conf;
    std::vector<bool> removed(boxes.size(), false);

    for (int i = (int)order.size() - 1; i >= 0; --i) {
        int idx = order[i];
        if (removed[idx]) continue;

        keep.push_back(boxes[idx]);
        keep_conf.push_back(conf_scores[idx]);

        float x1 = boxes[idx][0], y1 = boxes[idx][1];
        float x2 = boxes[idx][2], y2 = boxes[idx][3];
        float area1 = (x2 - x1) * (y2 - y1);

        for (int j = 0; j < i; ++j) {
            int idx2 = order[j];
            if (removed[idx2]) continue;

            float xx1 = std::max(x1, boxes[idx2][0]);
            float yy1 = std::max(y1, boxes[idx2][1]);
            float xx2 = std::min(x2, boxes[idx2][2]);
            float yy2 = std::min(y2, boxes[idx2][3]);

            float w = std::max(0.0f, xx2 - xx1);
            float h = std::max(0.0f, yy2 - yy1);
            float inter = w * h;
            float area2 = (boxes[idx2][2] - boxes[idx2][0]) * (boxes[idx2][3] - boxes[idx2][1]);
            float iou = inter / (area1 + area2 - inter);

            if (iou > iou_thresh) removed[idx2] = true;
        }
    }
    return { keep, keep_conf };
}

// ------------------------
// Filter detections (multi-class safe)
// ------------------------
std::vector<std::vector<float>> filterDetections(const std::vector<std::vector<float>>& results, float conf_thresh) {
    std::vector<std::vector<float>> filtered;

    for (const auto& det : results) {
        if (det.size() == 6) { // already x,y,w,h,class,conf
            if (det[5] > conf_thresh)
                filtered.push_back(det);
        }
        else { // multi-class output from ONNX
            int num_classes = det.size() - 4;
            int cls_id = std::distance(det.begin() + 4, std::max_element(det.begin() + 4, det.end()));
            float conf = det[4 + cls_id];
            if (conf > conf_thresh) {
                std::vector<float> new_det = { det[0], det[1], det[2], det[3], (float)cls_id, conf };
                filtered.push_back(new_det);
            }
        }
    }
    return filtered;
}

// ------------------------
// Rescale boxes back to original image size
// ------------------------
std::pair<std::vector<std::vector<float>>, std::vector<float>> rescaleBack(
    const std::vector<std::vector<float>>& results,
    int img_w, int img_h, int input_size = 640)
{
    std::vector<std::vector<float>> boxes;
    std::vector<float> conf_scores;

    for (auto& r : results) {
        float cx = r[0] / input_size * img_w;
        float cy = r[1] / input_size * img_h;
        float w = r[2] / input_size * img_w;
        float h = r[3] / input_size * img_h;

        float x1 = cx - w / 2.0f;
        float y1 = cy - h / 2.0f;
        float x2 = cx + w / 2.0f;
        float y2 = cy + h / 2.0f;

        int cls_id = static_cast<int>(r[4]);
        float conf = r[5];

        boxes.push_back({ x1, y1, x2, y2, (float)cls_id });
        conf_scores.push_back(conf);
    }

    return NMS(boxes, conf_scores);
}

// ------------------------
// Main
// ------------------------
int main() {
    try {
        Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "YOLOv8");
        Ort::SessionOptions session_options;
        session_options.SetIntraOpNumThreads(1);

        const wchar_t* model_path = L"yolov8n.onnx";
        Ort::Session session(env, model_path, session_options);
        Ort::AllocatorWithDefaultOptions allocator;

        // -----------------------------
        // Load images
        // -----------------------------
        std::vector<std::string> all_images;
        for (const auto& entry : fs::directory_iterator("animals-tests")) {
            if (entry.is_regular_file()) all_images.push_back(entry.path().string());
        }
        if (all_images.empty()) { std::cerr << "No images found\n"; return -1; }

        // shuffle and pick 8
        std::shuffle(all_images.begin(), all_images.end(), std::mt19937{ std::random_device{}() });
        if (all_images.size() > 8) all_images.resize(8);

        Ort::AllocatedStringPtr input_name_ptr = session.GetInputNameAllocated(0, allocator);
        const char* input_name = input_name_ptr.get();
        Ort::AllocatedStringPtr output_name_ptr = session.GetOutputNameAllocated(0, allocator);
        const char* output_name = output_name_ptr.get();

        const int input_size = 640;
        const float conf_thresh = 0.25f;
        std::vector<std::string> classes = { "person","bicycle","car","motorbike","aeroplane","bus","train","truck",
            "boat","traffic light","fire hydrant","stop sign","parking meter","bench","bird","cat",
            "dog","horse","sheep","cow","elephant","bear","zebra","giraffe","backpack","umbrella",
            "handbag","tie","suitcase","frisbee","skis","snowboard","sports ball","kite",
            "baseball bat","baseball glove","skateboard","surfboard","tennis racket","bottle",
            "wine glass","cup","fork","knife","spoon","bowl","banana","apple","sandwich",
            "orange","broccoli","carrot","hot dog","pizza","donut","cake","chair","sofa",
            "pottedplant","bed","diningtable","toilet","tvmonitor","laptop","mouse","remote",
            "keyboard","cell phone","microwave","oven","toaster","sink","refrigerator","book",
            "clock","vase","scissors","teddy bear","hair drier","toothbrush" };

        std::vector<cv::Mat> vis_images;

        for (const auto& image_path : all_images) {
            cv::Mat img = cv::imread(image_path);
            if (img.empty()) { std::cerr << "Failed to read: " << image_path << "\n"; continue; }

            cv::Mat img_resized;
            cv::resize(img, img_resized, cv::Size(input_size, input_size));
            img_resized.convertTo(img_resized, CV_32F, 1.0f / 255.0f);

            // HWC -> CHW
            std::vector<float> input_tensor_values(input_size * input_size * 3);
            for (int y = 0; y < input_size; ++y) {
                for (int x = 0; x < input_size; ++x) {
                    cv::Vec3f px = img_resized.at<cv::Vec3f>(y, x);
                    input_tensor_values[x + y * input_size + 0 * input_size * input_size] = px[2]; // R
                    input_tensor_values[x + y * input_size + 1 * input_size * input_size] = px[1]; // G
                    input_tensor_values[x + y * input_size + 2 * input_size * input_size] = px[0]; // B
                }
            }

            std::vector<int64_t> input_dims = { 1, 3, input_size, input_size };
            Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
            Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
                mem_info, input_tensor_values.data(), input_tensor_values.size(), input_dims.data(), input_dims.size()
            );

            auto output_tensors = session.Run(Ort::RunOptions{ nullptr }, &input_name, &input_tensor, 1, &output_name, 1);
            float* output_data = output_tensors.front().GetTensorMutableData<float>();

            int num_det = 8400;
            int num_class = 80; // COCO
            std::vector<std::vector<float>> detections;

            // Build detections like Python (x,y,w,h,class_probs...)
            for (int i = 0; i < num_det; ++i) {
                std::vector<float> det;
                det.push_back(output_data[i]);                 // x
                det.push_back(output_data[i + num_det]);      // y
                det.push_back(output_data[i + 2 * num_det]);  // w
                det.push_back(output_data[i + 3 * num_det]);  // h
                for (int c = 0; c < num_class; ++c)           // class probs
                    det.push_back(output_data[i + (4 + c) * num_det]);
                detections.push_back(det);
            }

            auto filtered = filterDetections(detections, conf_thresh);
            auto nms_res = rescaleBack(filtered, img.cols, img.rows, input_size);
            auto& final_boxes = nms_res.first;
            auto& final_scores = nms_res.second;

            // Draw boxes with 2 decimal precision
            for (size_t i = 0; i < final_boxes.size(); ++i) {
                int x1 = (int)final_boxes[i][0];
                int y1 = (int)final_boxes[i][1];
                int x2 = (int)final_boxes[i][2];
                int y2 = (int)final_boxes[i][3];
                int cls_id = (int)final_boxes[i][4];
                float conf = final_scores[i];

                cv::rectangle(img, cv::Point(x1, y1), cv::Point(x2, y2), cv::Scalar(0, 255, 255), 3);
                std::stringstream ss;
                ss << classes[cls_id] << " " << std::fixed << std::setprecision(2) << conf;
                cv::putText(img, ss.str(), cv::Point(x1, y1 - 10),
                    cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(255, 255, 0), 2);
            }

            vis_images.push_back(img);
        }

        // -----------------------------
        // Display grid with aspect ratio preserved
        // -----------------------------
        if (vis_images.empty()) {
            std::cerr << "No images to display!\n";
            return -1;
        }

        int rows = 2, cols = 4;
        int cell_w = 256, cell_h = 256;
        cv::Mat grid(rows * cell_h, cols * cell_w, vis_images[0].type(), cv::Scalar(0, 0, 0));

        for (size_t i = 0; i < vis_images.size(); ++i) {
            int r = i / cols;
            int c = i % cols;

            cv::Mat img = vis_images[i];
            cv::Mat resized;
            float scale = std::min((float)cell_w / img.cols, (float)cell_h / img.rows);
            int new_w = (int)(img.cols * scale);
            int new_h = (int)(img.rows * scale);

            cv::resize(img, resized, cv::Size(new_w, new_h));

            cv::Mat canvas(cell_h, cell_w, img.type(), cv::Scalar(0, 0, 0));
            int offset_x = (cell_w - new_w) / 2;
            int offset_y = (cell_h - new_h) / 2;
            resized.copyTo(canvas(cv::Rect(offset_x, offset_y, new_w, new_h)));

            cv::Rect roi(c * cell_w, r * cell_h, cell_w, cell_h);
            canvas.copyTo(grid(roi));
        }

        cv::namedWindow("YOLOv8 ONNX Grid", cv::WINDOW_AUTOSIZE);
        cv::imshow("YOLOv8 ONNX Grid", grid);
        cv::waitKey(0);
        cv::destroyAllWindows();

    }
    catch (const Ort::Exception& e) {
        std::cerr << "ONNX Runtime error: " << e.what() << std::endl;
        return -1;
    }

    return 0;
}
