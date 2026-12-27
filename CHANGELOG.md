# Changelog

## 0.20261227.0

### Security
- `msgpack` floor raised to 1.2.3 on Python 3.10 and newer, for the crash and memory-leak advisories GHSA-6v7p-g79w-8964 and GHSA-j586-36cw-2gc2. Python 3.8 and 3.9 keep the old floor because no fixed release supports them.
- CI and release workflows: `pip` 26.3.1 (from 25.0.1, six advisories) and current `build` tooling, with every GitHub Action pinned to a commit SHA.
- A malformed `faissx_API_KEYS` entry no longer writes the API key to the log. The error now names the position of the entry.
- Dependabot now checks Python dependencies and GitHub Actions weekly.

## 0.20260708.0

### Performance
- Removed a ~100ms latency floor from every server operation: the task worker now signals results via a condition variable instead of polling with a 100ms sleep.
- Index persistence no longer blocks requests on disk I/O. Mutations mark an index dirty; it is serialized at most once per interval (default 5s, configurable via `FAISSX_PERSIST_INTERVAL`, `0` restores synchronous writes) and written to disk atomically by a background thread, with a guaranteed flush on shutdown. Combined effect on a sequential add workload: ~220x faster (103ms → 0.47ms per add).
- Hot-path debug logging no longer stringifies full request/response payloads when debug logging is disabled.
- The client no longer reconfigures ZMQ socket options on every request; options are applied on connect and refreshed only when the timeout changes.

### Fixed
- Server `create_index` now falls back to `faiss.index_factory` for standard FAISS descriptor strings it has no bespoke handler for (e.g. `SQ8`, `IVF50,PQ8x8`, OPQ chains) instead of rejecting them.
- `IndexScalarQuantizer` now auto-trains the remote index on first add, mirroring local-mode behavior; previously the server rejected adds to untrained scalar quantizer indexes.
- Repaired a stale `Index` import in `binary_base.py` that broke all binary index tests at collection time.
- Task IDs in the server task worker are now collision-free (monotonic counter instead of `str(time.time())`).

### Testing
- The test suite is now hermetic and fully green (81/81): conftest starts the source tree's server on a dynamically allocated port instead of relying on whatever listens on `tcp://localhost:45678`, the global client singleton is reset between tests to remove order-dependent failures, and the auth tests launch the server via `python -m faissx.server.cli` so they work from a source checkout.
- Added coverage for debounced persistence, synchronous-mode persistence (`persist_interval=0`), and cancellation of pending writes on index deletion.

---

## 0.20260422.0

### Added
- Single-source dual distribution packaging for `faissx` and `faissx-gpu`, with the GPU variant built from the same codebase and package namespace.
- Build-variant regression coverage in `tests/test_build_config.py` for CPU defaults, GPU metadata, and invalid variant handling.

### Changed
- Moved release metadata into build-time configuration so `FAISSX_BUILD_VARIANT=gpu` publishes `faissx-gpu` with `faiss-gpu`, while the default build continues publishing `faissx` with `faiss-cpu`.
- Updated release workflows to lint packaging files and build both CPU and GPU distributions from the same repository.
- Narrowed GPU distribution metadata to the currently supported `faiss-gpu` Python range (`>=3.8,<3.11`).
- Cleaned packaging manifests and compatibility comments to match the new dual-publish flow.

### Testing
- Added CI wheel-build validation for both package variants.
- Verified local packaging artifacts for both `faissx` and `faissx-gpu` before release.

---

## 0.20260403.0

### Fixed
- Server `data_dir` now persists FAISS indexes to disk and automatically reloads them on restart.
- `data_dir` path handling now expands `~` (home directory) in server configuration.
- Index lifecycle operations now keep persisted files in sync (create/add/train/reset/remove/delete).

### Testing
- Added server persistence coverage in `tests/test_server_data_dir_persistence.py`:
  - Restart persistence with the configured `data_dir`
  - home-path expansion behavior for `~/...`

---

## 0.20260128.1

### Fixed
- CI reliability improvements for integration tests by ensuring the FAISSx server is started before test execution.
- Docker release workflow sequencing fixes so Docker build/publish runs only after a successful Release workflow.
- Build metadata/hash corrections in `build.txt` for consistent release artifacts.

---

## 0.20260128.0

### Changed
- Switched project versioning from SemVer to **SCalVer** (`YYYYMMDD.patch`) for release numbering.

### Added
- New GitHub workflows for CI on `develop` and RC/release automation.
- CalVer release workflow integration.

### Fixed
- Ruff lint fixes and FAISS-specific lint rule configuration updates.

## 0.0.3 (General Availability)

### New Features

#### Index Types and Transformations
- **IndexPreTransform**: Modular vector transformation framework with standardized API
  - L2NormTransform for unit-length normalization
  - PCATransform for dimensionality reduction
  - RemapDimensionsTransform for feature selection
- **Binary Vector Support**: Comprehensive binary index implementations
  - BinaryIndex base class with efficient Hamming distance calculations
  - IndexBinaryFlat for exact binary vector search
  - IndexBinaryIVF for fast approximate search with inverted file structure
  - IndexBinaryHash for hash-based binary vector lookup
- **Core Index Optimizations**: Enhanced implementations of key index types
  - IndexPQ with robust vector extraction and fallback strategies
  - IndexIVFScalarQuantizer with improved training strategies
  - IndexIDMap and IndexIDMap2 for custom vector IDs with batched operations

#### Advanced Operations
- **Factory Pattern**: Create indices from string descriptions using `index_factory`
- **Index Persistence**: Direct index save/load with `write_index`/`read_index`
- **Index Modification**: Merge and split indices with optimized vector operations
- **Vector Reconstruction**: Perfect floating-point precision reconstruction
  - Single vector reconstruction (`reconstruct`)
  - Batch reconstruction (`reconstruct_n`) for efficiency
- **Vector Caching**: Intelligent caching across all index implementations
- **Batched Processing**: Optimized handling of large vector operations

#### Optimization Controls
- **Search Parameters**: Fine-grained control over nprobe, efSearch, k_factor
- **Training Parameters**: Configurable n_iter, min_points_per_centroid
- **HNSW Parameters**: efConstruction and search-time controls
- **Memory Management**:
  - Memory mapping for large indices
  - Usage limits and tracking with configurable thresholds
  - Automatic unloading of unused indices
  - I/O buffer size controls

### Authentication & Security
- **Multi-Tenant Authentication**: Production-ready authentication system
  - Support for CLI auth-keys format ("key1:tenant1,key2:tenant2")
  - JSON auth-file format support
  - Complete tenant data isolation
  - Comprehensive logging of authentication events

### Reliability & Error Handling
- **Connection Resilience**: Robust error handling and recovery
  - Configurable retry attempts with exponential backoff
  - Automatic reconnection on network failures
  - Connection health monitoring with event callbacks
  - Graceful degradation for server connectivity issues
- **Enhanced Error Recovery**: Improved handling of common error conditions
- **Server Compatibility**: Better compatibility across different server implementations

### Bug Fixes
- **Authentication**: Fixed critical server-side authentication enforcement
- **Vector Reconstruction**: Resolved architectural issues affecting precision
- **API Consistency**: Fixed method inconsistencies in IVF-PQ implementation
- **Training Behavior**: Corrected scalar quantizer training to match FAISS behavior
- **Environment Variables**: Fixed server port configuration handling

### Documentation & Testing
- **Comprehensive Test Suite**: Full coverage of optimized implementations
- **Enhanced Examples**: Extended example suite demonstrating advanced features
- **API Documentation**: Improved documentation for advanced usage patterns
- **Authentication Tests**: Complete test coverage for multi-tenant scenarios

---

## 0.0.2

Initial release of FAISSx, a high-performance vector database proxy using FAISS and ZeroMQ.

### Added

#### Project Infrastructure
- Project renamed from FAISS-Proxy to FAISSx
- Directory structure reorganized (faissx, client, server, examples, data)
- Build system configured (setup.py, MANIFEST.in)
- Documentation updated
- Basic Docker deployment

#### Server Implementation
- ZeroMQ server application structure
- Authentication with API keys
- FAISS manager for vector operations
- Binary protocol for CRUD operations on indices
- Vector addition and search operations
- Tenant isolation for multi-application deployments
- Docker container setup
- Comprehensive server documentation with API protocol details

#### Client Implementation
- Client package structure
- Configuration management
- Remote API client using ZeroMQ
- IndexFlatL2 implementation with API parity to FAISS
- Documentation for client usage
- Drop-in replacement behavior for seamless FAISS integration
- Test suite for client functionality


## 0.0.1

Initial release of FAISSx, a high-performance vector database proxy using FAISS and ZeroMQ.
