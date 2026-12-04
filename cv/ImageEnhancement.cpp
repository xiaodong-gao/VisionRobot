#include "ImageEnhancement.h"
#include "../profiler/Profiler.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace {

cv::Mat ToFloat(const cv::Mat& src)
{
    cv::Mat dst;
    src.convertTo(dst, CV_MAKETYPE(CV_32F, src.channels()));
    return dst;
}

cv::Mat RestoreType(const cv::Mat& src, const cv::Mat& reference)
{
    cv::Mat dst;
    src.convertTo(dst, reference.type());
    return dst;
}

// output = (1 + amount) * source - amount * blurred
cv::Mat AddDetail(const cv::Mat& source, const cv::Mat& blurred, double amount)
{
    cv::Mat dst;
    cv::addWeighted(source, 1.0 + amount, blurred, -amount, 0.0, dst);
    return dst;
}

void CheckPercentile(double lowPercent, double highPercent)
{
    if (lowPercent < 0 || highPercent > 100 || lowPercent >= highPercent)
        throw std::invalid_argument("Invalid percentile range");
}

cv::Mat ChannelHistogram(const cv::Mat& channel)
{
    const int channels[] = {0};
    const int hist_size[] = {256};
    const float range[] = {0.0f, 256.0f};
    const float* ranges[] = {range};
    cv::Mat histogram;
    cv::calcHist(&channel, 1, channels, cv::Mat(), histogram, 1, hist_size, ranges, true, false);
    return histogram;
}

void CumulativeHistogram(const cv::Mat& histogram, double cdf[256])
{
    const float* bins = histogram.ptr<float>();
    double sum = 0.0;
    for (int i = 0; i < 256; ++i) {
        sum += bins[i];
        cdf[i] = sum;
    }
    if (sum > 0.0) {
        for (int i = 0; i < 256; ++i)
            cdf[i] /= sum;
    }
}

cv::Mat MatchingLut(const double template_cdf[256], const double data_cdf[256])
{
    cv::Mat lut(1, 256, CV_8U);
    uchar* table = lut.ptr<uchar>();
    int matched = 0;
    for (int level = 0; level < 256; ++level) {
        while (matched < 255 && template_cdf[matched] < data_cdf[level])
            ++matched;
        table[level] = static_cast<uchar>(matched);
    }
    return lut;
}

}  // namespace

void ImageEnhancement::CheckInput(const cv::Mat& src)
{
    if (src.empty())
        throw std::invalid_argument("ImageEnhancement: empty input");

    const int depth = src.depth();
    if (depth != CV_8U && depth != CV_16U && depth != CV_16S && depth != CV_32F && depth != CV_64F)
        throw std::invalid_argument("Unsupported image depth");
}

cv::Mat ImageEnhancement::ToFloat(const cv::Mat& src)
{
    return ::ToFloat(src);
}

cv::Mat ImageEnhancement::RestoreType(const cv::Mat& src, const cv::Mat& reference)
{
    return ::RestoreType(src, reference);
}

cv::Mat ImageEnhancement::ToGray(const cv::Mat& src)
{
    CheckInput(src);
    if (src.channels() == 1)
        return src;

    cv::Mat dst;
    if (src.channels() == 3)
        cv::cvtColor(src, dst, cv::COLOR_BGR2GRAY);
    else if (src.channels() == 4)
        cv::cvtColor(src, dst, cv::COLOR_BGRA2GRAY);
    else
        throw std::invalid_argument("Unsupported channel count");
    return dst;
}

cv::Mat ImageEnhancement::LinearContrast(const cv::Mat& src, double alpha, double beta)
{
    CheckInput(src);
    cv::Mat dst;
    src.convertTo(dst, -1, alpha, beta);
    return dst;
}

cv::Mat ImageEnhancement::HistogramEqualization(const cv::Mat& src)
{
    CheckInput(src);
    if (src.type() != CV_8UC1)
        throw std::invalid_argument("HistogramEqualization requires CV_8UC1");

    cv::Mat dst;
    cv::equalizeHist(src, dst);
    return dst;
}

cv::Mat ImageEnhancement::CLAHE(const cv::Mat& src, double clipLimit, cv::Size tileGridSize)
{
    ZoneScopedN("ImageEnhancement::CLAHE");
    CheckInput(src);
    if (clipLimit <= 0 || tileGridSize.width <= 0 || tileGridSize.height <= 0)
        throw std::invalid_argument("Invalid CLAHE parameters");
    if (src.depth() != CV_8U && src.depth() != CV_16U)
        throw std::invalid_argument("CLAHE requires 8-bit or 16-bit input");

    cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(clipLimit, tileGridSize);
    if (src.channels() == 1) {
        cv::Mat dst;
        clahe->apply(src, dst);
        return dst;
    }

    if (src.channels() == 3 && src.depth() == CV_8U) {
        cv::Mat lab;
        cv::cvtColor(src, lab, cv::COLOR_BGR2Lab);
        cv::Mat luminance;
        cv::extractChannel(lab, luminance, 0);
        clahe->apply(luminance, luminance);
        cv::insertChannel(luminance, lab, 0);
        cv::Mat dst;
        cv::cvtColor(lab, dst, cv::COLOR_Lab2BGR);
        return dst;
    }

    throw std::invalid_argument("Color CLAHE supports CV_8UC3 only");
}

cv::Mat ImageEnhancement::GammaCorrection(const cv::Mat& src, double gamma)
{
    CheckInput(src);
    if (gamma <= 0)
        throw std::invalid_argument("Gamma must be positive");

    if (src.depth() == CV_8U) {
        cv::Mat lut(1, 256, CV_8U);
        uchar* table = lut.ptr<uchar>();
        for (int i = 0; i < 256; ++i)
            table[i] = cv::saturate_cast<uchar>(std::pow(i / 255.0, gamma) * 255.0);

        cv::Mat dst;
        cv::LUT(src, lut, dst);
        return dst;
    }

    if (src.depth() != CV_16U)
        throw std::invalid_argument("GammaCorrection supports CV_8U and CV_16U");

    // A 64 KB table stays in cache. Applying it avoids a full-frame float copy.
    std::vector<float> table(65536);
    for (int i = 0; i < 65536; ++i)
        table[i] = static_cast<float>(std::pow(i / 65535.0, gamma) * 65535.0);

    cv::Mat dst(src.size(), src.type());
    const int samples = src.cols * src.channels();
    cv::parallel_for_(cv::Range(0, src.rows), [&](const cv::Range& range) {
        for (int y = range.start; y < range.end; ++y) {
            const ushort* source = src.ptr<ushort>(y);
            ushort* destination = dst.ptr<ushort>(y);
            for (int x = 0; x < samples; ++x)
                destination[x] = cv::saturate_cast<ushort>(table[source[x]]);
        }
    });
    return dst;
}

cv::Mat ImageEnhancement::USM(const cv::Mat& src, double sigma, double amount, double threshold)
{
    CheckInput(src);
    if (sigma < 0 || amount < 0 || threshold < 0)
        throw std::invalid_argument("Invalid USM parameters");

    cv::Mat srcFloat = ::ToFloat(src);
    cv::Mat blurred;
    cv::GaussianBlur(srcFloat, blurred, cv::Size(), sigma);

    if (threshold <= 0)
        return ::RestoreType(AddDetail(srcFloat, blurred, amount), src);

    cv::Mat detail;
    cv::subtract(srcFloat, blurred, detail);
    cv::Mat mask;
    cv::compare(cv::abs(detail), threshold, mask, cv::CMP_GT);
    cv::Mat enhanced = AddDetail(srcFloat, blurred, amount);
    enhanced.copyTo(srcFloat, mask);
    return ::RestoreType(srcFloat, src);
}

cv::Mat ImageEnhancement::LaplacianSharpen(const cv::Mat& src, double amount, int kernelSize)
{
    CheckInput(src);
    cv::Mat srcFloat = ::ToFloat(src);
    cv::Mat laplacian;
    cv::Laplacian(srcFloat, laplacian, CV_32F, kernelSize);
    cv::Mat dst = srcFloat - amount * laplacian;
    return ::RestoreType(dst, src);
}

cv::Mat ImageEnhancement::HighBoost(const cv::Mat& src, double amount, int kernelSize, double sigma)
{
    CheckInput(src);
    if (kernelSize <= 0 || kernelSize % 2 == 0 || sigma < 0 || amount < 0)
        throw std::invalid_argument("Invalid HighBoost parameters");

    cv::Mat srcFloat = ::ToFloat(src);
    cv::Mat blurred;
    cv::GaussianBlur(srcFloat, blurred, cv::Size(kernelSize, kernelSize), sigma);
    return ::RestoreType(AddDetail(srcFloat, blurred, amount), src);
}

cv::Mat ImageEnhancement::SobelEnhance(const cv::Mat& src, double amount, int kernelSize)
{
    CheckInput(src);
    if (kernelSize <= 0 || kernelSize % 2 == 0)
        throw std::invalid_argument("Invalid Sobel kernel size");

    const cv::Mat gray = ToGray(src);
    cv::Mat gx;
    cv::Mat gy;
    cv::Mat magnitude;
    cv::Sobel(gray, gx, CV_32F, 1, 0, kernelSize);
    cv::Sobel(gray, gy, CV_32F, 0, 1, kernelSize);
    cv::magnitude(gx, gy, magnitude);

    cv::Mat grayFloat = ::ToFloat(gray);
    cv::addWeighted(grayFloat, 1.0, magnitude, amount, 0.0, grayFloat);
    return ::RestoreType(grayFloat, gray);
}

cv::Mat ImageEnhancement::ScharrEnhance(const cv::Mat& src, double amount)
{
    CheckInput(src);
    const cv::Mat gray = ToGray(src);
    cv::Mat gx;
    cv::Mat gy;
    cv::Mat magnitude;
    cv::Scharr(gray, gx, CV_32F, 1, 0);
    cv::Scharr(gray, gy, CV_32F, 0, 1);
    cv::magnitude(gx, gy, magnitude);

    cv::Mat grayFloat = ::ToFloat(gray);
    cv::addWeighted(grayFloat, 1.0, magnitude, amount, 0.0, grayFloat);
    return ::RestoreType(grayFloat, gray);
}

cv::Mat ImageEnhancement::LaplacianEnhance(const cv::Mat& src, double amount, int kernelSize)
{
    CheckInput(src);
    const cv::Mat gray = ToGray(src);
    cv::Mat grayFloat = ::ToFloat(gray);
    cv::Mat laplacian;
    cv::Laplacian(grayFloat, laplacian, CV_32F, kernelSize);
    cv::Mat dst = grayFloat - amount * laplacian;
    return ::RestoreType(dst, gray);
}

cv::Mat ImageEnhancement::GaborEnhance(const cv::Mat& src, double theta, double sigma,
    double lambda, double gamma, int kernelSize)
{
    CheckInput(src);
    if (sigma <= 0 || lambda <= 0 || gamma <= 0 || kernelSize <= 0 || kernelSize % 2 == 0)
        throw std::invalid_argument("Invalid Gabor parameters");

    const cv::Mat gray = ToGray(src);
    const cv::Mat grayFloat = ::ToFloat(gray);
    const cv::Mat kernel = cv::getGaborKernel(
        cv::Size(kernelSize, kernelSize), sigma, theta, lambda, gamma, 0, CV_32F);

    cv::Mat response;
    cv::filter2D(grayFloat, response, CV_32F, kernel);
    return response;
}

cv::Mat ImageEnhancement::MultiGaborEnhance(const cv::Mat& src, const std::vector<double>& angles,
    double sigma, double lambda, double gamma, int kernelSize)
{
    CheckInput(src);
    if (angles.empty())
        throw std::invalid_argument("Gabor angles are empty");
    if (sigma <= 0 || lambda <= 0 || gamma <= 0 || kernelSize <= 0 || kernelSize % 2 == 0)
        throw std::invalid_argument("Invalid Gabor parameters");

    const cv::Mat gray = ToGray(src);
    const cv::Mat grayFloat = ::ToFloat(gray);
    cv::Mat maxResponse = cv::Mat::zeros(gray.size(), CV_32F);
    cv::Mat response;
    cv::Mat absResponse;

    for (double angle : angles) {
        const cv::Mat kernel = cv::getGaborKernel(
            cv::Size(kernelSize, kernelSize), sigma, angle, lambda, gamma, 0, CV_32F);
        cv::filter2D(grayFloat, response, CV_32F, kernel);
        cv::absdiff(response, cv::Scalar(0), absResponse);
        cv::max(maxResponse, absResponse, maxResponse);
    }
    return maxResponse;
}

cv::Mat ImageEnhancement::LocalContrastEnhance(const cv::Mat& src, double amount, int kernelSize, double sigma)
{
    CheckInput(src);
    if (kernelSize <= 0 || kernelSize % 2 == 0 || sigma < 0 || amount < 0)
        throw std::invalid_argument("Invalid local contrast parameters");

    cv::Mat srcFloat = ::ToFloat(src);
    cv::Mat localMean;
    cv::GaussianBlur(srcFloat, localMean, cv::Size(kernelSize, kernelSize), sigma);
    return ::RestoreType(AddDetail(srcFloat, localMean, amount), src);
}

cv::Mat ImageEnhancement::TopHatEnhance(const cv::Mat& src, cv::Size kernelSize)
{
    CheckInput(src);
    const cv::Mat gray = ToGray(src);
    const cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, kernelSize);
    cv::Mat dst;
    cv::morphologyEx(gray, dst, cv::MORPH_TOPHAT, kernel);
    return dst;
}

cv::Mat ImageEnhancement::BlackHatEnhance(const cv::Mat& src, cv::Size kernelSize)
{
    CheckInput(src);
    const cv::Mat gray = ToGray(src);
    const cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, kernelSize);
    cv::Mat dst;
    cv::morphologyEx(gray, dst, cv::MORPH_BLACKHAT, kernel);
    return dst;
}

cv::Mat ImageEnhancement::BackgroundSuppress(const cv::Mat& src, int kernelSize, double amount)
{
    CheckInput(src);
    if (kernelSize <= 0 || kernelSize % 2 == 0 || amount < 0)
        throw std::invalid_argument("Invalid background suppression parameters");

    cv::Mat srcFloat = ::ToFloat(src);
    cv::Mat background;
    cv::GaussianBlur(srcFloat, background, cv::Size(kernelSize, kernelSize), 0);
    return ::RestoreType(AddDetail(srcFloat, background, amount), src);
}

cv::Mat ImageEnhancement::PercentileStretch(const cv::Mat& src, double lowPercent, double highPercent)
{
    CheckInput(src);
    CheckPercentile(lowPercent, highPercent);

    const cv::Mat gray = ToGray(src);
    cv::Mat samples;
    if (gray.isContinuous())
        gray.reshape(1, 1).convertTo(samples, CV_32F);
    else
        gray.clone().reshape(1, 1).convertTo(samples, CV_32F);

    float* data = samples.ptr<float>();
    const size_t count = samples.total();
    const size_t lowIndex = static_cast<size_t>((lowPercent / 100.0) * (count - 1));
    const size_t highIndex = static_cast<size_t>((highPercent / 100.0) * (count - 1));
    std::nth_element(data, data + highIndex, data + count);
    const float highValue = data[highIndex];
    float lowValue = highValue;
    if (lowIndex < highIndex) {
        std::nth_element(data, data + lowIndex, data + highIndex);
        lowValue = data[lowIndex];
    }

    if (highValue <= lowValue)
        return cv::Mat::zeros(src.size(), src.type());

    const double scale = 255.0 / (highValue - lowValue);
    cv::Mat stretched;
    ::ToFloat(src).convertTo(stretched, CV_32F, scale, -scale * lowValue);
    return ::RestoreType(stretched, src);
}

cv::Mat ImageEnhancement::Normalize(const cv::Mat& src, double alpha, double beta)
{
    CheckInput(src);
    cv::Mat dst;
    cv::normalize(src, dst, alpha, beta, cv::NORM_MINMAX);
    return dst;
}

ImageEnhancement::BrightnessNormalizeResult ImageEnhancement::NormalizeBrightness(
    const cv::Mat& template_image,
    const cv::Mat& data_image)
{
    ZoneScopedN("ImageEnhancement::NormalizeBrightness");
    CheckInput(template_image);
    CheckInput(data_image);
    if (template_image.depth() != CV_8U || data_image.depth() != CV_8U)
        throw std::invalid_argument("NormalizeBrightness requires CV_8U images");
    if (template_image.channels() != data_image.channels())
        throw std::invalid_argument("NormalizeBrightness requires the same channel count");

    std::vector<cv::Mat> template_channels;
    std::vector<cv::Mat> data_channels;
    cv::split(template_image, template_channels);
    cv::split(data_image, data_channels);

    BrightnessNormalizeResult result;
    result.template_histogram.reserve(template_channels.size());
    result.data_histogram.reserve(data_channels.size());
    result.normalized_histogram.reserve(data_channels.size());
    std::vector<cv::Mat> normalized_channels;
    normalized_channels.reserve(data_channels.size());

    for (size_t channel = 0; channel < data_channels.size(); ++channel) {
        const cv::Mat template_hist = ChannelHistogram(template_channels[channel]);
        const cv::Mat data_hist = ChannelHistogram(data_channels[channel]);
        double template_cdf[256];
        double data_cdf[256];
        CumulativeHistogram(template_hist, template_cdf);
        CumulativeHistogram(data_hist, data_cdf);

        cv::Mat normalized;
        cv::LUT(data_channels[channel], MatchingLut(template_cdf, data_cdf), normalized);
        result.template_histogram.push_back(template_hist);
        result.data_histogram.push_back(data_hist);
        result.normalized_histogram.push_back(ChannelHistogram(normalized));
        normalized_channels.push_back(std::move(normalized));
    }

    cv::merge(normalized_channels, result.image);
    return result;
}
