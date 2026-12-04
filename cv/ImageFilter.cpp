#include "ImageFilter.h"
#include "../profiler/Profiler.h"

#include <opencv2/imgproc.hpp>
#include <opencv2/photo.hpp>

#include <stdexcept>

void ImageFilter::CheckInput(const cv::Mat& src)
{
    if (src.empty())
        throw std::invalid_argument("ImageFilter: input image is empty");
}

cv::Mat ImageFilter::CreateKernel(cv::Size kernelSize, int shape)
{
    if (kernelSize.width <= 0 || kernelSize.height <= 0)
        throw std::invalid_argument("Invalid kernel size");
    return cv::getStructuringElement(shape, kernelSize);
}

cv::Mat ImageFilter::Morph(const cv::Mat& src, cv::Size kernelSize, int operation)
{
    CheckInput(src);
    cv::Mat dst;
    // OpenCV treats an empty kernel as a 3x3 rectangle, so the default path skips an allocation.
    const cv::Mat kernel = kernelSize == cv::Size(3, 3) ? cv::Mat() : CreateKernel(kernelSize);
    cv::morphologyEx(src, dst, operation, kernel);
    return dst;
}

cv::Mat ImageFilter::Mean(const cv::Mat& src, cv::Size kernelSize)
{
    CheckInput(src);
    cv::Mat dst;
    cv::blur(src, dst, kernelSize);
    return dst;
}

cv::Mat ImageFilter::Box(const cv::Mat& src, cv::Size kernelSize, bool normalize)
{
    CheckInput(src);
    cv::Mat dst;
    cv::boxFilter(src, dst, -1, kernelSize, cv::Point(-1, -1), normalize);
    return dst;
}

cv::Mat ImageFilter::Gaussian(const cv::Mat& src, cv::Size kernelSize, double sigmaX, double sigmaY)
{
    ZoneScopedN("ImageFilter::Gaussian");
    CheckInput(src);
    cv::Mat dst;
    cv::GaussianBlur(src, dst, kernelSize, sigmaX, sigmaY);
    return dst;
}

cv::Mat ImageFilter::Median(const cv::Mat& src, int kernelSize)
{
    CheckInput(src);
    cv::Mat dst;
    cv::medianBlur(src, dst, kernelSize);
    return dst;
}

cv::Mat ImageFilter::Bilateral(const cv::Mat& src, int diameter, double sigmaColor, double sigmaSpace)
{
    CheckInput(src);
    cv::Mat dst;
    cv::bilateralFilter(src, dst, diameter, sigmaColor, sigmaSpace);
    return dst;
}

cv::Mat ImageFilter::Stack(const cv::Mat& src, cv::Size kernelSize)
{
    CheckInput(src);
    cv::Mat dst;
    // cv::stackBlur was added in OpenCV 4.7 (imgproc). 4.6 has no equivalent,
    // so fall back to a Gaussian of the same window.
#if (CV_VERSION_MAJOR > 4) || (CV_VERSION_MAJOR == 4 && CV_VERSION_MINOR >= 7)
    cv::stackBlur(src, dst, kernelSize);
#else
    cv::GaussianBlur(src, dst, kernelSize, 0);
#endif
    return dst;
}

cv::Mat ImageFilter::SquareBox(const cv::Mat& src, cv::Size kernelSize, int ddepth)
{
    CheckInput(src);
    cv::Mat dst;
    cv::sqrBoxFilter(src, dst, ddepth, kernelSize);
    return dst;
}

cv::Mat ImageFilter::Filter2D(const cv::Mat& src, const cv::Mat& kernel, int ddepth)
{
    CheckInput(src);
    if (kernel.empty())
        throw std::invalid_argument("Empty filter kernel");

    cv::Mat dst;
    cv::filter2D(src, dst, ddepth, kernel);
    return dst;
}

cv::Mat ImageFilter::SepFilter2D(const cv::Mat& src, const cv::Mat& kernelX, const cv::Mat& kernelY, int ddepth)
{
    CheckInput(src);
    if (kernelX.empty() || kernelY.empty())
        throw std::invalid_argument("Empty separable kernel");

    cv::Mat dst;
    cv::sepFilter2D(src, dst, ddepth, kernelX, kernelY);
    return dst;
}

cv::Mat ImageFilter::Sobel(const cv::Mat& src, int dx, int dy, int kernelSize, int ddepth)
{
    CheckInput(src);
    cv::Mat dst;
    cv::Sobel(src, dst, ddepth, dx, dy, kernelSize);
    return dst;
}

cv::Mat ImageFilter::Scharr(const cv::Mat& src, int dx, int dy, int ddepth)
{
    CheckInput(src);
    cv::Mat dst;
    cv::Scharr(src, dst, ddepth, dx, dy);
    return dst;
}

cv::Mat ImageFilter::Laplacian(const cv::Mat& src, int kernelSize, int ddepth)
{
    CheckInput(src);
    cv::Mat dst;
    cv::Laplacian(src, dst, ddepth, kernelSize);
    return dst;
}

void ImageFilter::SpatialGradient(const cv::Mat& src, cv::Mat& gradX, cv::Mat& gradY, int kernelSize)
{
    CheckInput(src);
    if (src.type() != CV_8UC1)
        throw std::invalid_argument("SpatialGradient requires CV_8UC1 input");
    if (kernelSize != 3 && kernelSize != 5)
        throw std::invalid_argument("SpatialGradient kernel must be 3 or 5");

    cv::spatialGradient(src, gradX, gradY, kernelSize);
}

cv::Mat ImageFilter::Erode(const cv::Mat& src, cv::Size kernelSize)
{
    return Morph(src, kernelSize, cv::MORPH_ERODE);
}

cv::Mat ImageFilter::Dilate(const cv::Mat& src, cv::Size kernelSize)
{
    return Morph(src, kernelSize, cv::MORPH_DILATE);
}

cv::Mat ImageFilter::MorphOpen(const cv::Mat& src, cv::Size kernelSize)
{
    return Morph(src, kernelSize, cv::MORPH_OPEN);
}

cv::Mat ImageFilter::MorphClose(const cv::Mat& src, cv::Size kernelSize)
{
    return Morph(src, kernelSize, cv::MORPH_CLOSE);
}

cv::Mat ImageFilter::MorphGradient(const cv::Mat& src, cv::Size kernelSize)
{
    return Morph(src, kernelSize, cv::MORPH_GRADIENT);
}

cv::Mat ImageFilter::TopHat(const cv::Mat& src, cv::Size kernelSize)
{
    return Morph(src, kernelSize, cv::MORPH_TOPHAT);
}

cv::Mat ImageFilter::BlackHat(const cv::Mat& src, cv::Size kernelSize)
{
    return Morph(src, kernelSize, cv::MORPH_BLACKHAT);
}

cv::Mat ImageFilter::NLM(const cv::Mat& src, float h, int templateWindowSize, int searchWindowSize)
{
    CheckInput(src);
    if (src.channels() != 1)
        throw std::invalid_argument("NLM requires grayscale image");

    cv::Mat dst;
    cv::fastNlMeansDenoising(src, dst, h, templateWindowSize, searchWindowSize);
    return dst;
}

cv::Mat ImageFilter::NLMColored(const cv::Mat& src, float h, float hColor,
    int templateWindowSize, int searchWindowSize)
{
    CheckInput(src);
    if (src.channels() != 3)
        throw std::invalid_argument("NLMColored requires 3-channel image");

    cv::Mat dst;
    cv::fastNlMeansDenoisingColored(src, dst, h, hColor, templateWindowSize, searchWindowSize);
    return dst;
}

cv::Mat ImageFilter::EdgePreserving(const cv::Mat& src, int flags, float sigmaS, float sigmaR)
{
    CheckInput(src);
    cv::Mat dst;
    cv::edgePreservingFilter(src, dst, flags, sigmaS, sigmaR);
    return dst;
}

cv::Mat ImageFilter::DetailEnhance(const cv::Mat& src, float sigmaS, float sigmaR)
{
    CheckInput(src);
    cv::Mat dst;
    cv::detailEnhance(src, dst, sigmaS, sigmaR);
    return dst;
}

cv::Mat ImageFilter::Gabor(const cv::Mat& src, cv::Size kernelSize, double sigma, double theta,
    double lambda, double gamma, double psi)
{
    CheckInput(src);
    const cv::Mat kernel = cv::getGaborKernel(kernelSize, sigma, theta, lambda, gamma, psi, CV_32F);
    cv::Mat dst;
    cv::filter2D(src, dst, CV_32F, kernel);
    return dst;
}

cv::Mat ImageFilter::PyrDown(const cv::Mat& src)
{
    CheckInput(src);
    cv::Mat dst;
    cv::pyrDown(src, dst);
    return dst;
}

cv::Mat ImageFilter::PyrUp(const cv::Mat& src)
{
    CheckInput(src);
    cv::Mat dst;
    cv::pyrUp(src, dst);
    return dst;
}

cv::Mat ImageFilter::Normalize(const cv::Mat& src, double alpha, double beta, int normType)
{
    CheckInput(src);
    cv::Mat dst;
    cv::normalize(src, dst, alpha, beta, normType);
    return dst;
}
