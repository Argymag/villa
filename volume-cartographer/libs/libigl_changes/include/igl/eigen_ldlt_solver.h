#pragma once

#include <Eigen/SparseCholesky>
#include <Eigen/SparseCore>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace igl
{
// Expects a full-stored symmetric positive definite sparse matrix.
class EigenSlimLDLT
{
public:
  using MatrixType = Eigen::SparseMatrix<double>;
  using StorageIndex = MatrixType::StorageIndex;
  using SolverType =
    Eigen::SimplicialLDLT<MatrixType, Eigen::Lower, Eigen::AMDOrdering<StorageIndex>>;

  struct ResidualMetrics
  {
    double relative_residual = 0.0;
    double backward_error = 0.0;
  };

  void analyzePattern(const MatrixType& matrix)
  {
    analyzed_ = false;
    factorized_ = false;
    validateSquareNonempty(matrix);

    if (!matrix.isCompressed())
    {
      MatrixType compressed = matrix;
      compressed.makeCompressed();
      analyzePatternCompressed(compressed);
      return;
    }
    analyzePatternCompressed(matrix);
  }

  void factorize(const MatrixType& matrix)
  {
    // Invalidate prior factorization immediately so solve() is forbidden if any check fails.
    factorized_ = false;
    validateSquareNonempty(matrix);

    if (!matrix.isCompressed())
    {
      MatrixType compressed = matrix;
      compressed.makeCompressed();
      factorizeCompressed(compressed);
      return;
    }
    factorizeCompressed(matrix);
  }

  Eigen::VectorXd solve(const Eigen::VectorXd& rhs) const
  {
    if (!factorized_)
      throw std::logic_error("EigenSlimLDLT: solve() called without a valid factorization");
    if (rhs.size() != rows_)
      throw std::invalid_argument("EigenSlimLDLT: RHS size mismatch");
    if (!rhs.allFinite())
      throw std::runtime_error("EigenSlimLDLT: nonfinite RHS");

    Eigen::VectorXd x = solver_.solve(rhs);
    if (solver_.info() != Eigen::Success || !x.allFinite())
      throw std::runtime_error("EigenSlimLDLT: solve failed or produced nonfinite values");
    return x;
  }

  // Expects full-stored symmetric matrix L (matching slim.cpp build_linear_system).
  static ResidualMetrics computeResidualMetrics(
    const MatrixType& matrix,
    const Eigen::VectorXd& rhs,
    const Eigen::VectorXd& x)
  {
    if (matrix.rows() <= 0 || matrix.rows() != matrix.cols() ||
        rhs.size() != matrix.rows() || x.size() != matrix.cols())
      throw std::invalid_argument("EigenSlimLDLT: dimension mismatch in residual check");
    if (!rhs.allFinite() || !x.allFinite())
      throw std::runtime_error("EigenSlimLDLT: nonfinite RHS or solution in residual check");

    const Eigen::VectorXd residual = matrix * x - rhs;
    if (!residual.allFinite())
      throw std::runtime_error("EigenSlimLDLT: nonfinite residual");

    const double res_norm2 = residual.stableNorm();
    const double rhs_norm2 = rhs.stableNorm();
    if (!std::isfinite(res_norm2) || !std::isfinite(rhs_norm2))
      throw std::runtime_error("EigenSlimLDLT: residual norm overflow");
    const double rel_res = rhs_norm2 > 0.0 ? (res_norm2 / rhs_norm2) : res_norm2;

    Eigen::VectorXd row_abs_sum = Eigen::VectorXd::Zero(matrix.rows());
    for (Eigen::Index col = 0; col < matrix.outerSize(); ++col)
      for (MatrixType::InnerIterator it(matrix, col); it; ++it)
        row_abs_sum(it.row()) += std::abs(it.value());

    const double norm_l_inf = row_abs_sum.maxCoeff();
    const double res_inf = residual.lpNorm<Eigen::Infinity>();
    const double x_inf = x.lpNorm<Eigen::Infinity>();
    const double rhs_inf = rhs.lpNorm<Eigen::Infinity>();
    const double denom = norm_l_inf * x_inf + rhs_inf;
    if (!std::isfinite(norm_l_inf) || !std::isfinite(denom))
      throw std::runtime_error("EigenSlimLDLT: backward error scale overflow");
    const double bwd_err = denom > 0.0 ? (res_inf / denom) : res_inf;

    if (!std::isfinite(rel_res) || !std::isfinite(bwd_err))
      throw std::runtime_error("EigenSlimLDLT: nonfinite residual metrics");
    return ResidualMetrics{rel_res, bwd_err};
  }

  static ResidualMetrics verifyResidual(
    const MatrixType& matrix,
    const Eigen::VectorXd& rhs,
    const Eigen::VectorXd& x,
    double max_rel_residual = 1e-2,
    double max_backward_error = 1e-6)
  {
    const ResidualMetrics m = computeResidualMetrics(matrix, rhs, x);
    if (m.relative_residual > max_rel_residual || m.backward_error > max_backward_error)
    {
      std::ostringstream oss;
      oss << std::setprecision(12)
          << "EigenSlimLDLT: residual check failed (relative_residual=" << m.relative_residual
          << ", backward_error=" << m.backward_error << ")";
      throw std::runtime_error(oss.str());
    }
    return m;
  }

  bool isFactorized() const noexcept { return factorized_; }
  std::size_t patternAnalysisCount() const noexcept { return pattern_analysis_count_; }

private:
  static void validateSquareNonempty(const MatrixType& matrix)
  {
    if (matrix.rows() <= 0 || matrix.rows() != matrix.cols())
      throw std::invalid_argument("EigenSlimLDLT: matrix must be nonempty and square");
  }

  static void validateFiniteCompressed(const MatrixType& matrix)
  {
    const double* values = matrix.valuePtr();
    const Eigen::Index nnz = matrix.nonZeros();
    for (Eigen::Index k = 0; k < nnz; ++k)
    {
      if (!std::isfinite(values[k]))
        throw std::runtime_error("EigenSlimLDLT: nonfinite matrix coefficient");
    }
  }

  bool matchesAnalyzedPattern(const MatrixType& matrix) const
  {
    if (!analyzed_ || matrix.rows() != rows_ || matrix.cols() != rows_)
      return false;
    if (static_cast<std::size_t>(matrix.nonZeros()) != inner_indices_.size())
      return false;
    const StorageIndex* outer = matrix.outerIndexPtr();
    const StorageIndex* inner = matrix.innerIndexPtr();
    return std::equal(outer_starts_.begin(), outer_starts_.end(), outer) &&
           (inner_indices_.empty() || std::equal(inner_indices_.begin(), inner_indices_.end(), inner));
  }

  void analyzePatternCompressed(const MatrixType& matrix)
  {
    analyzed_ = false;
    solver_.analyzePattern(matrix);
    if (solver_.info() != Eigen::Success)
      throw std::runtime_error("EigenSlimLDLT: symbolic pattern analysis failed");

    rows_ = matrix.rows();
    const StorageIndex* outer = matrix.outerIndexPtr();
    const StorageIndex* inner = matrix.innerIndexPtr();
    outer_starts_.assign(outer, outer + matrix.outerSize() + 1);
    inner_indices_.clear();
    if (matrix.nonZeros() != 0)
      inner_indices_.assign(inner, inner + matrix.nonZeros());
    analyzed_ = true;
    ++pattern_analysis_count_;
  }

  void factorizeCompressed(const MatrixType& matrix)
  {
    validateFiniteCompressed(matrix);
    if (!matchesAnalyzedPattern(matrix))
      analyzePatternCompressed(matrix);

    solver_.factorize(matrix);
    if (solver_.info() != Eigen::Success)
      throw std::runtime_error("EigenSlimLDLT: numerical factorization failed");

    // Numerical pivot diagnostic (not a formal SPD proof): reject nonfinite,
    // zero, or negative pivots without introducing an arbitrary ratio cutoff.
    const auto d = solver_.vectorD();
    if (d.size() != rows_ || !d.allFinite())
      throw std::runtime_error("EigenSlimLDLT: nonfinite pivot encountered in LDLT");

    const double min_pivot = d.minCoeff();
    if (!(min_pivot > 0.0))
    {
      std::ostringstream oss;
      oss << std::setprecision(12)
          << "EigenSlimLDLT: non-positive pivot in LDLT (min_pivot=" << min_pivot << ")";
      throw std::runtime_error(oss.str());
    }

    factorized_ = true;
  }

  SolverType solver_;
  Eigen::Index rows_ = 0;
  std::vector<StorageIndex> outer_starts_;
  std::vector<StorageIndex> inner_indices_;
  bool analyzed_ = false;
  bool factorized_ = false;
  std::size_t pattern_analysis_count_ = 0;
};
}  // namespace igl

