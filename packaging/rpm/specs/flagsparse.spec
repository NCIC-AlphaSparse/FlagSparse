%global debug_package %{nil}

# Distros that ship pyproject-rpm-macros (Fedora, EL9+) build via the
# %%pyproject_* macro family — that path is unchanged. Distros without
# it (openEuler 24.03, EL8-family) fall back to a plain pip
# wheel/install build. Capability-detected at parse time, so the build
# container must have its python toolchain installed before rpmbuild
# runs (both Dockerfile.rpm paths do).
%if %{defined pyproject_wheel}
%global has_pyproject_macros 1
%else
%global has_pyproject_macros 0
%endif

Name:           python3-flagsparse
Version:        0.4.0
Release:        0.rc1%{?dist}
Summary:        FlagSparse — sparse compute kernels for FlagOS

License:        Apache-2.0
URL:            https://github.com/flagos-ai/FlagSparse
%global upstream_tag %{lua:local v=rpm.expand('%{version}'); local r=rpm.expand('%{release}'); local p=r:match('^0[.](rc[0-9]+)'); print('v'..v..(p or ''))}
Source0:        %{url}/archive/refs/tags/%{upstream_tag}.tar.gz#/flagsparse-%{version}.tar.gz
BuildArch:      noarch
BuildRequires:  python3-devel
BuildRequires:  python3-setuptools >= 61
BuildRequires:  python3-wheel
BuildRequires:  python3-pip
%if %{has_pyproject_macros}
BuildRequires:  pyproject-rpm-macros
%endif

%description
Sparse matrix operators (SpMM, SpMV, sampled dense-dense) for FlagOS-supported accelerators.

%prep
%autosetup -n flagsparse-%{version}

%build
%if %{has_pyproject_macros}
%pyproject_wheel
%else
%{__python3} -m pip wheel --no-deps --no-build-isolation --wheel-dir dist .
%endif

%install
%if %{has_pyproject_macros}
%pyproject_install
%pyproject_save_files flagsparse
%else
%{__python3} -m pip install --no-deps --no-index --no-warn-script-location \
    --root %{buildroot} --prefix /usr dist/*.whl
%endif

%check
# Smoke import and package-tree check against the staged sitelib directory.
# Runs from /tmp so the source tree cannot shadow buildroot, verifies s.origin
# resolves inside buildroot, and exercises top-level lazy import (which does
# not load install-time torch/triton backends).
(cd /tmp && \
    STAGED_SITELIB="%{buildroot}%{python3_sitelib}" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH="%{buildroot}%{python3_sitelib}" \
    %{__python3} -c "import importlib.util, os, pathlib; exp = pathlib.Path(os.environ['STAGED_SITELIB']).resolve(); s = importlib.util.find_spec('flagsparse'); assert s and s.origin, 'flagsparse not findable'; origin = pathlib.Path(s.origin).resolve(); assert os.path.commonpath([str(exp), str(origin)]) == str(exp), f'unexpected origin {origin} outside {exp}'; import flagsparse; assert flagsparse.__version__, 'empty __version__'; print('OK: flagsparse at', origin, 'version', flagsparse.__version__)")
missing_pkg_dirs="$(find "%{buildroot}%{python3_sitelib}/flagsparse" -name '*.py' -exec dirname {} \; | sort -u | while read -r d; do [ -f "$d/__init__.py" ] || echo "$d"; done)"
if [ -n "$missing_pkg_dirs" ]; then
    echo "ERROR: installed Python directories missing __init__.py:"
    echo "$missing_pkg_dirs"
    exit 1
fi
echo "OK: every installed Python module directory carries __init__.py"

%if %{has_pyproject_macros}
%files -f %{pyproject_files}
%license LICENSE
%else
%files
%license LICENSE
%{python3_sitelib}/flagsparse/
# Globbed, not %%{version}: the dist-info directory is named for the version in
# pyproject.toml, which is not necessarily this spec's Version -- a release
# pipeline may stamp the spec to the version the release manifest names while
# the Python metadata keeps its own. Binding the two made the build fail with
# "Directory not found" rather than produce a package with a mismatched
# version, which is the better failure but still a failure.
%{python3_sitelib}/flagsparse-*.dist-info/
%endif

%changelog
* Wed Dec 16 2026 FlagOS Contributors <contact@flagos.io> - 0.4.0-0.rc1
- Align placeholder spec version with 0.4.0rc1 and add import/subpackage checks.

* Sat Jul 11 2026 FlagOS Contributors <contact@flagos.io> - 1.0.0-1
- Add pip-based fallback for distros without pyproject-rpm-macros
  (openEuler 24.03); Fedora build path unchanged.

* Wed May 13 2026 FlagOS Contributors <contact@flagos.io> - 1.0.0-1
- Initial RPM packaging.
