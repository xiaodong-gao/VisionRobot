#pragma once

#include <opencv2/core.hpp>

#include <vector>

// Contrast, detail, edge, texture, and defect enhancement.
// Detail operators share one formula: output = source + amount * (source - low_frequency).
// DetectManagement calls CLAHE after the Gaussian filter.
class ImageEnhancement {
public:
    // dst = alpha * src + beta. alpha > 1 stretches contrast.
    static cv::Mat LinearContrast(const cv::Mat& src, double alpha = 1.5, double beta = 0.0);

    // Global histogram equalization. Input must be CV_8UC1.
    static cv::Mat HistogramEqualization(const cv::Mat& src);

    // Local histogram equalization. Color input is CV_8UC3 and only the Lab L channel is changed.
    static cv::Mat CLAHE(const cv::Mat& src, double clipLimit = 2.0, cv::Size tileGridSize = cv::Size(8, 8));

    // dst = max_value * (src / max_value) ^ gamma. gamma < 1 lifts shadows.
    static cv::Mat GammaCorrection(const cv::Mat& src, double gamma = 1.0);

    // Unsharp mask. Detail below threshold is left unchanged.
    static cv::Mat USM(const cv::Mat& src, double sigma = 1.5, double amount = 1.5, double threshold = 0);

    // dst = src - amount * Laplacian(src).
    static cv::Mat LaplacianSharpen(const cv::Mat& src, double amount = 1.0, int kernelSize = 3);

    // Stronger unsharp mask: dst = src + amount * (src - Gaussian(src)).
    static cv::Mat HighBoost(const cv::Mat& src, double amount = 1.5, int kernelSize = 5, double sigma = 1.5);

    // Add the gradient magnitude back onto the gray image.
    static cv::Mat SobelEnhance(const cv::Mat& src, double amount = 1.0, int kernelSize = 3);
    static cv::Mat ScharrEnhance(const cv::Mat& src, double amount = 1.0);
    static cv::Mat LaplacianEnhance(const cv::Mat& src, double amount = 1.0, int kernelSize = 3);

    // One oriented Gabor response, returned as CV_32F.
    static cv::Mat GaborEnhance(const cv::Mat& src, double theta = 0.0, double sigma = 3.0,
        double lambda = 8.0, double gamma = 0.5, int kernelSize = 21);

    // Per-pixel maximum of the absolute responses over angles.
    static cv::Mat MultiGaborEnhance(const cv::Mat& src, const std::vector<double>& angles,
        double sigma = 3.0, double lambda = 8.0, double gamma = 0.5, int kernelSize = 21);

    // Same formula as HighBoost, with an explicit local window.
    static cv::Mat LocalContrastEnhance(const cv::Mat& src, double amount = 1.0,
        int kernelSize = 15, double sigma = 0.0);

    // Bright peaks smaller than the kernel. The result is gray.
    static cv::Mat TopHatEnhance(const cv::Mat& src, cv::Size kernelSize = cv::Size(15, 15));

    // Dark pits smaller than the kernel. The result is gray.
    static cv::Mat BlackHatEnhance(const cv::Mat& src, cv::Size kernelSize = cv::Size(15, 15));

    // Remove a large Gaussian background and add the residual back.
    static cv::Mat BackgroundSuppress(const cv::Mat& src, int kernelSize = 51, double amount = 1.0);

    // Map the gray percentile range to 0..255 and apply that scale to every channel.
    static cv::Mat PercentileStretch(const cv::Mat& src, double lowPercent = 1.0, double highPercent = 99.0);

    static cv::Mat Normalize(const cv::Mat& src, double alpha = 0, double beta = 255);

    // Histograms are CV_32FC1 with 256 bins, one entry per channel in split order.
    struct BrightnessNormalizeResult {
        cv::Mat image;
        std::vector<cv::Mat> template_histogram;
        std::vector<cv::Mat> data_histogram;
        std::vector<cv::Mat> normalized_histogram;
    };

    // Match each channel of the data image to the same channel of the template.
    // Both images must be CV_8U and have the same channel count. Sizes may differ.
    static BrightnessNormalizeResult NormalizeBrightness(
        const cv::Mat& template_image,
        const cv::Mat& data_image);

    // BGR or BGRA to gray. A one-channel image is returned as a header, without copying pixels.
    static cv::Mat ToGray(const cv::Mat& src);

private:
    static void CheckInput(const cv::Mat& src);
    static cv::Mat ToFloat(const cv::Mat& src);
    static cv::Mat RestoreType(const cv::Mat& src, const cv::Mat& reference);
};
