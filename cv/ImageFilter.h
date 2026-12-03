#pragma once

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

// Neighborhood operators: smooth, convolve, gradient, morphology, denoise.
// Each call reads src and returns a new image. DetectManagement uses Gaussian before detection.
class ImageFilter {
public:
    // Box average. kernelSize must be positive and odd.
    static cv::Mat Mean(const cv::Mat& src, cv::Size kernelSize = cv::Size(3, 3));

    // Box filter. normalize=true matches Mean. normalize=false returns the raw sum.
    static cv::Mat Box(const cv::Mat& src, cv::Size kernelSize = cv::Size(3, 3), bool normalize = true);

    // Gaussian. Size(0, 0) derives the kernel from sigmaX.
    static cv::Mat Gaussian(const cv::Mat& src, cv::Size kernelSize = cv::Size(3, 3),
        double sigmaX = 0, double sigmaY = 0);

    // Median of an odd window. Removes salt-and-pepper noise.
    static cv::Mat Median(const cv::Mat& src, int kernelSize = 3);

    // Edge-preserving smooth. diameter, sigmaColor, and sigmaSpace control the range and space weights.
    static cv::Mat Bilateral(const cv::Mat& src, int diameter = 9,
        double sigmaColor = 75, double sigmaSpace = 75);

    // Stack blur. Approximates a Gaussian with less cost than GaussianBlur.
    // OpenCV 4.7+ calls cv::stackBlur. 4.6 and earlier use GaussianBlur of the same window.
    static cv::Mat Stack(const cv::Mat& src, cv::Size kernelSize = cv::Size(5, 5));

    // Sum of squares in the window, used to estimate local variance.
    static cv::Mat SquareBox(const cv::Mat& src, cv::Size kernelSize = cv::Size(3, 3), int ddepth = CV_32F);

    // Arbitrary convolution. ddepth=-1 keeps the source depth.
    static cv::Mat Filter2D(const cv::Mat& src, const cv::Mat& kernel, int ddepth = -1);

    // Separable convolution: one horizontal pass then one vertical pass.
    static cv::Mat SepFilter2D(const cv::Mat& src, const cv::Mat& kernelX, const cv::Mat& kernelY, int ddepth = -1);

    // Partial derivative. dx and dy are 0 or 1, and they are not both 0.
    static cv::Mat Sobel(const cv::Mat& src, int dx, int dy, int kernelSize = 3, int ddepth = CV_32F);
    static cv::Mat Scharr(const cv::Mat& src, int dx, int dy, int ddepth = CV_32F);
    static cv::Mat Laplacian(const cv::Mat& src, int kernelSize = 3, int ddepth = CV_32F);

    // Writes CV_16SC1 gradients. src must be CV_8UC1, and kernelSize is 3 or 5.
    static void SpatialGradient(const cv::Mat& src, cv::Mat& gradX, cv::Mat& gradY, int kernelSize = 3);

    static cv::Mat Erode(const cv::Mat& src, cv::Size kernelSize = cv::Size(3, 3));
    static cv::Mat Dilate(const cv::Mat& src, cv::Size kernelSize = cv::Size(3, 3));
    static cv::Mat MorphOpen(const cv::Mat& src, cv::Size kernelSize = cv::Size(3, 3));
    static cv::Mat MorphClose(const cv::Mat& src, cv::Size kernelSize = cv::Size(3, 3));
    static cv::Mat MorphGradient(const cv::Mat& src, cv::Size kernelSize = cv::Size(3, 3));
    static cv::Mat TopHat(const cv::Mat& src, cv::Size kernelSize = cv::Size(3, 3));
    static cv::Mat BlackHat(const cv::Mat& src, cv::Size kernelSize = cv::Size(3, 3));

    // Non-local means. NLM is grayscale. NLMColored is BGR.
    static cv::Mat NLM(const cv::Mat& src, float h = 10, int templateWindowSize = 7, int searchWindowSize = 21);
    static cv::Mat NLMColored(const cv::Mat& src, float h = 10, float hColor = 10,
        int templateWindowSize = 7, int searchWindowSize = 21);

    // Domain-transform smooth and detail boost. Both expect a color image.
    static cv::Mat EdgePreserving(const cv::Mat& src, int flags = 1, float sigmaS = 60, float sigmaR = 0.4f);
    static cv::Mat DetailEnhance(const cv::Mat& src, float sigmaS = 10, float sigmaR = 0.15f);

    // One oriented bandpass. The result is CV_32F.
    static cv::Mat Gabor(const cv::Mat& src, cv::Size kernelSize = cv::Size(21, 21),
        double sigma = 5.0, double theta = 0, double lambda = 10, double gamma = 0.5, double psi = 0);

    static cv::Mat PyrDown(const cv::Mat& src);
    static cv::Mat PyrUp(const cv::Mat& src);

    static cv::Mat Normalize(const cv::Mat& src, double alpha = 0, double beta = 255, int normType = cv::NORM_MINMAX);

private:
    static void CheckInput(const cv::Mat& src);
    static cv::Mat CreateKernel(cv::Size kernelSize, int shape = cv::MORPH_RECT);
    static cv::Mat Morph(const cv::Mat& src, cv::Size kernelSize, int operation);
};
