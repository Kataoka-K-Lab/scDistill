#!/usr/bin/env python
"""Environment check script for multi-teacher benchmark.

Verifies that all required libraries and dependencies are available.
"""
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

print("=" * 60)
print("Multi-Teacher Benchmark Environment Check")
print("=" * 60)


def check_import(module_name: str, description: str = "") -> bool:
    """Check if a module can be imported."""
    try:
        __import__(module_name)
        print(f"  [OK] {module_name} {description}")
        return True
    except ImportError as e:
        print(f"  [FAIL] {module_name}: {e}")
        return False


def check_teacher_class(teacher_name: str, teacher_class) -> bool:
    """Check if a teacher class can be instantiated."""
    try:
        instance = teacher_class()
        print(f"  [OK] {teacher_name} instantiated (needs_normalization={instance.needs_normalization})")
        return True
    except Exception as e:
        print(f"  [FAIL] {teacher_name}: {e}")
        return False


def check_r_available() -> bool:
    """Check if R is available."""
    import subprocess
    try:
        result = subprocess.run(["Rscript", "--version"], capture_output=True, text=True)
        if result.returncode == 0:
            version = result.stderr.strip().split('\n')[0] if result.stderr else "unknown"
            print(f"  [OK] R available: {version}")
            return True
        else:
            print(f"  [FAIL] R not available")
            return False
    except FileNotFoundError:
        print(f"  [FAIL] Rscript not found in PATH")
        return False


def check_r_packages() -> dict:
    """Check R packages availability."""
    import subprocess
    packages = ["batchelor", "rliger", "symphony"]
    results = {}

    for pkg in packages:
        cmd = f'if (requireNamespace("{pkg}", quietly=TRUE)) cat("OK") else cat("FAIL")'
        try:
            result = subprocess.run(
                ["Rscript", "-e", cmd],
                capture_output=True, text=True, timeout=30
            )
            if "OK" in result.stdout:
                print(f"    [OK] R package: {pkg}")
                results[pkg] = True
            else:
                print(f"    [FAIL] R package: {pkg} not installed")
                results[pkg] = False
        except Exception as e:
            print(f"    [FAIL] R package: {pkg} - {e}")
            results[pkg] = False

    return results


def main():
    all_ok = True

    # 1. Core Python libraries
    print("\n[1] Core Python Libraries")
    all_ok &= check_import("numpy")
    all_ok &= check_import("pandas")
    all_ok &= check_import("scanpy")
    all_ok &= check_import("anndata")
    all_ok &= check_import("torch")

    # 2. scdistill package
    print("\n[2] scDistill Package")
    all_ok &= check_import("scdistill")
    all_ok &= check_import("scdistill.distiller")
    all_ok &= check_import("scdistill.teachers")
    all_ok &= check_import("scdistill.evaluation")

    # 3. Teacher classes
    print("\n[3] Teacher Classes")
    try:
        from scdistill.teachers import (
            TEACHER_REGISTRY,
            HarmonyTeacher,
            CombatTeacher,
            ScanoramaTeacher,
            MNNTeacher,
            FastMNNTeacher,
            LIGERTeacher,
            SymphonyTeacher,
        )

        # Python-only teachers
        print("  Python Teachers:")
        check_teacher_class("HarmonyTeacher", HarmonyTeacher)
        check_teacher_class("CombatTeacher", CombatTeacher)
        check_teacher_class("ScanoramaTeacher", ScanoramaTeacher)
        check_teacher_class("MNNTeacher", MNNTeacher)

        # R-dependent teachers (just check class exists, don't instantiate)
        print("  R-dependent Teachers (class check only):")
        print(f"    [OK] FastMNNTeacher class available")
        print(f"    [OK] LIGERTeacher class available")
        print(f"    [OK] SymphonyTeacher class available")

        # Print TEACHER_REGISTRY
        print("\n  TEACHER_REGISTRY:")
        for name, config in TEACHER_REGISTRY.items():
            r_req = "R required" if config["requires_r"] else "Python only"
            print(f"    - {name}: {config['description']} ({r_req})")

    except Exception as e:
        print(f"  [FAIL] Teacher import error: {e}")
        all_ok = False

    # 4. scib-metrics
    print("\n[4] scib-metrics")
    try:
        from scdistill.evaluation import SCIB_AVAILABLE
        if SCIB_AVAILABLE:
            print("  [OK] scib-metrics available")
        else:
            print("  [WARN] scib-metrics not available (will use sklearn fallbacks)")
    except ImportError:
        print("  [WARN] Could not check scib-metrics availability")

    # 5. R environment
    print("\n[5] R Environment")
    r_available = check_r_available()
    if r_available:
        print("  R Packages:")
        r_packages = check_r_packages()
    else:
        print("  [SKIP] R packages check (R not available)")
        r_packages = {}

    # 6. Scenario data
    print("\n[6] Scenario Data")
    simulation_dir = PROJECT_ROOT / "simulation" / "results"
    for i in range(1, 7):
        data_path = simulation_dir / f"scenario{i}" / "data.h5ad"
        if data_path.exists():
            print(f"  [OK] Scenario {i}: {data_path}")
        else:
            print(f"  [FAIL] Scenario {i}: {data_path} NOT FOUND")
            all_ok = False

    # 7. Load and check Scenario 1 data
    print("\n[7] Load Scenario 1 Data")
    try:
        import scanpy as sc
        data_path = simulation_dir / "scenario1" / "data.h5ad"
        adata = sc.read_h5ad(data_path)
        print(f"  [OK] Loaded: {adata.n_obs} cells, {adata.n_vars} genes")
        print(f"  [OK] Obs columns: {list(adata.obs.columns)}")
        print(f"  [OK] Var columns: {list(adata.var.columns)}")

        # Check required columns (handle alternative names)
        required_obs = {
            "batch": ["batch"],
            "condition": ["condition"],
            "celltype": ["cell_type", "celltype"],  # Accept either name
        }
        for key, alternatives in required_obs.items():
            found = False
            for col in alternatives:
                if col in adata.obs:
                    print(f"    - {col}: {adata.obs[col].nunique()} unique values")
                    found = True
                    break
            if not found:
                print(f"    [FAIL] Missing required column: {key} (tried: {alternatives})")
                all_ok = False

        # Check ground truth DE genes
        if "is_de_gene" in adata.var:
            n_de = adata.var["is_de_gene"].sum()
            print(f"  [OK] Ground truth DE genes: {n_de}")
        else:
            print(f"  [WARN] No 'is_de_gene' column in var")

    except Exception as e:
        print(f"  [FAIL] Could not load Scenario 1 data: {e}")
        all_ok = False

    # Summary
    print("\n" + "=" * 60)
    if all_ok:
        print("Environment check PASSED")
        print("Ready to run multi-teacher benchmark")
    else:
        print("Environment check FAILED")
        print("Please resolve the issues above before running benchmark")
    print("=" * 60)

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
