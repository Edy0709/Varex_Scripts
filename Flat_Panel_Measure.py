import ctypes
import threading
import numpy as np

# ==============================================================================
# 1. CONSTANTS FROM Acq.h
# ==============================================================================
HIS_ALL_OK = 0                         # Return code meaning "no error"
XIF_ALL = 0xFFFFFFFF                   # Initialize all XISL subsystems
XIF_XISL = 0x00000001                  # Initialize ONLY core XISL (XIF_XISL = 1) instead of XIF_ALL (0xFFFFFFFF)
HIS_SEQ_ONE_BUFFER = 0x2               # Store all N frames sequentially in 1 buffer
HIS_SYNCMODE_FREE_RUNNING = 4          # Continuous free-running trigger mode
HIS_MAX_TIMINGS = 8                    # Detector supports 8 timing modes (T0..T7)

# On 64-bit Windows (XIS_ARCH_64), ACQDESCPOS is void* (8 bytes); on 32-bit it is UINT (4 bytes)
IS_64BIT = ctypes.sizeof(ctypes.c_void_p) == 8
ACQDESCPOS_TYPE = ctypes.c_void_p if IS_64BIT else ctypes.c_uint

# C function-pointer type for DLL callbacks: void CALLBACK func(HACQDESC hAcqDesc)
CALLBACK_TYPE = ctypes.WINFUNCTYPE(None, ctypes.c_void_p)


# ==============================================================================
# 2. DETECTOR CONTROLLER CLASS
# ==============================================================================
class VarexDetector:
    """Simple Python interface to the Varex XISL C DLL."""

    def __init__(self, dll_path: str):
        # Load the manufacturer's DLL into memory.
        # WinDLL is used because Acq.h declares functions with WINAPI (__stdcall).
        self.dll = ctypes.WinDLL(dll_path)
        self._configure_dll_signatures()

        # Empty C pointer (void* = NULL) that the SDK will fill with our detector handle
        self.handle = ctypes.c_void_p()
        self.rows = 0
        self.cols = 0

        # Python thread events to wait cleanly for C callbacks
        self._acq_finished = threading.Event()
        self.frames_captured = 0

        # IMPORTANT: Keep C callback objects stored on `self`!
        # If stored only in local variables, Python's garbage collector will delete them
        # while the C DLL is still running, causing a crash.
        self._c_on_frame = CALLBACK_TYPE(self._on_end_frame)
        self._c_on_acq = CALLBACK_TYPE(self._on_end_acquisition)

    def _configure_dll_signatures(self):
        """
        Tell ctypes the exact C argument types (argtypes) and return type (restype)
        from Acq.h. A compiled .dll has no header info, so without this Python can
        misread 64-bit pointers and crash.
        """
        d = self.dll
        c_uint_p = ctypes.POINTER(ctypes.c_uint)
        c_uint16_p = ctypes.POINTER(ctypes.c_uint16)
        c_uint32_p = ctypes.POINTER(ctypes.c_uint32)
        c_void_p_p = ctypes.POINTER(ctypes.c_void_p)

        # HIS_RETURN Acquisition_Global_Init(XIS_Init_Flags flags)
        d.Acquisition_Global_Init.argtypes = [ctypes.c_uint32]
        d.Acquisition_Global_Init.restype = ctypes.c_uint

        # HIS_RETURN Acquisition_Global_Cleanup(void)
        d.Acquisition_Global_Cleanup.argtypes = []
        d.Acquisition_Global_Cleanup.restype = ctypes.c_uint

        # HIS_RETURN Acquisition_EnumSensors(UINT *pdwNumSensors, BOOL bEnableIRQ, BOOL bAlwaysOpen)
        d.Acquisition_EnumSensors.argtypes = [c_uint_p, ctypes.c_int, ctypes.c_int]
        d.Acquisition_EnumSensors.restype = ctypes.c_uint

        # HIS_RETURN Acquisition_GetNextSensor(ACQDESCPOS *Pos, HACQDESC *phAcqDesc)
        d.Acquisition_GetNextSensor.argtypes = [ctypes.POINTER(ACQDESCPOS_TYPE), c_void_p_p]
        d.Acquisition_GetNextSensor.restype = ctypes.c_uint

        # HIS_RETURN Acquisition_GetConfiguration(...)
        d.Acquisition_GetConfiguration.argtypes = [
            ctypes.c_void_p, c_uint_p, c_uint_p, c_uint_p, c_uint_p, c_uint_p,
            ctypes.POINTER(ctypes.c_int), c_uint32_p, c_uint32_p, c_uint32_p, c_uint32_p
        ]
        d.Acquisition_GetConfiguration.restype = ctypes.c_uint

        # HIS_RETURN Acquisition_SetCallbacksAndMessages(...)
        d.Acquisition_SetCallbacksAndMessages.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint,
            CALLBACK_TYPE, CALLBACK_TYPE
        ]
        d.Acquisition_SetCallbacksAndMessages.restype = ctypes.c_uint

        # HIS_RETURN Acquisition_SetCameraGain(HACQDESC hAcqDesc, WORD wMode)
        d.Acquisition_SetCameraGain.argtypes = [ctypes.c_void_p, ctypes.c_uint16]
        d.Acquisition_SetCameraGain.restype = ctypes.c_uint

        # HIS_RETURN Acquisition_SetCameraMode(HACQDESC hAcqDesc, UINT dwMode)
        d.Acquisition_SetCameraMode.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        d.Acquisition_SetCameraMode.restype = ctypes.c_uint

        # HIS_RETURN Acquisition_GetIntTimes(HACQDESC hAcqDesc, double *dblIntTime, int *nIntTimes)
        d.Acquisition_GetIntTimes.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int)
        ]
        d.Acquisition_GetIntTimes.restype = ctypes.c_uint

        # HIS_RETURN Acquisition_SetFrameSyncMode(HACQDESC hAcqDesc, DWORD dwMode)
        d.Acquisition_SetFrameSyncMode.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        d.Acquisition_SetFrameSyncMode.restype = ctypes.c_uint

        # HIS_RETURN Acquisition_DefineDestBuffers(HACQDESC, unsigned short*, UINT, UINT, UINT)
        d.Acquisition_DefineDestBuffers.argtypes = [
            ctypes.c_void_p, c_uint16_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint
        ]
        d.Acquisition_DefineDestBuffers.restype = ctypes.c_uint

        # HIS_RETURN Acquisition_Acquire_Image(HACQDESC, UINT, UINT, UINT, WORD*, DWORD*, DWORD*)
        d.Acquisition_Acquire_Image.argtypes = [
            ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            c_uint16_p, c_uint32_p, c_uint32_p
        ]
        d.Acquisition_Acquire_Image.restype = ctypes.c_uint

        # HIS_RETURN Acquisition_Abort(HACQDESC hAcqDesc)
        d.Acquisition_Abort.argtypes = [ctypes.c_void_p]
        d.Acquisition_Abort.restype = ctypes.c_uint

        # HIS_RETURN Acquisition_Close(HACQDESC hAcqDesc)
        d.Acquisition_Close.argtypes = [ctypes.c_void_p]
        d.Acquisition_Close.restype = ctypes.c_uint

    def _check(self, status: int, func_name: str):
        """Raise a clear Python error if any DLL function fails."""
        if status != HIS_ALL_OK:
            raise RuntimeError(f"{func_name} failed with XISL error code: {status}")

    # --- C Callbacks (executed automatically by the DLL's background thread) ---
    def _on_end_frame(self, h_acq_desc):
        self.frames_captured += 1

    def _on_end_acquisition(self, h_acq_desc):
        self._acq_finished.set()  # Wake up the waiting main thread

    # --- Lifecycle Management ---
    def connect(self):
        """Initialize the XISL library, find the detector, and retrieve its handle."""
        self._check(self.dll.Acquisition_Global_Init(XIF_XISL), "Acquisition_Global_Init")

        # Allocate a 4-byte C unsigned int so the DLL can write the sensor count into it
        num_sensors = ctypes.c_uint(0)
        # bEnableIRQ = 1 (required), bAlwaysOpen = 0 (don't steal port if another app uses it)
        self._check(
            self.dll.Acquisition_EnumSensors(ctypes.byref(num_sensors), 1, 0),
            "Acquisition_EnumSensors"
        )
        if num_sensors.value == 0:
            raise RuntimeError("No Varex detector found. Check power and data cables.")

        # Pos = 0 tells GetNextSensor to grab the first available sensor
        pos = ACQDESCPOS_TYPE(0)
        self._check(
            self.dll.Acquisition_GetNextSensor(ctypes.byref(pos), ctypes.byref(self.handle)),
            "Acquisition_GetNextSensor"
        )

        # Query image dimensions (pass None for configuration outputs we don't need)
        rows = ctypes.c_uint(0)
        cols = ctypes.c_uint(0)
        self._check(
            self.dll.Acquisition_GetConfiguration(
                self.handle, None, ctypes.byref(rows), ctypes.byref(cols),
                None, None, None, None, None, None, None
            ),
            "Acquisition_GetConfiguration"
        )
        self.rows = rows.value
        self.cols = cols.value

        # Register our Python callbacks with the SDK
        self._check(
            self.dll.Acquisition_SetCallbacksAndMessages(
                self.handle, None, 0, 0, self._c_on_frame, self._c_on_acq
            ),
            "Acquisition_SetCallbacksAndMessages"
        )
        print(f"Connected to detector ({self.rows} x {self.cols} pixels).")

    def close(self):
        """Release the detector handle cleanly."""
        if self.handle:
            self.dll.Acquisition_Abort(self.handle)
            self.dll.Acquisition_Close(self.handle)
            self.handle = ctypes.c_void_p()
        self.dll.Acquisition_Global_Cleanup()
        print("Detector connection closed.")

    # Allow usage with Python's `with VarexDetector(...) as det:` statement
    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    # --- Detector Configuration & Acquisition ---
    def set_gain(self, gain_level: int):
        """Set hardware amplifier capacitance level (e.g., 0 to 6). Must be called when idle."""
        self._check(
            self.dll.Acquisition_SetCameraGain(self.handle, gain_level),
            "Acquisition_SetCameraGain"
        )

    def set_timing_mode(self, timing_mode: int):
        """Set readout timing mode (0 = T0 fastest ... 7 = T7 slowest). Must be called when idle."""
        self._check(
            self.dll.Acquisition_SetCameraMode(self.handle, timing_mode),
            "Acquisition_SetCameraMode"
        )

    def get_integration_times(self) -> list[float]:
        """Return the available integration times for T0..T7."""
        # Allocate a C array of 8 doubles: double times[8];
        times_array = (ctypes.c_double * HIS_MAX_TIMINGS)()
        n_times = ctypes.c_int(HIS_MAX_TIMINGS)
        self._check(
            self.dll.Acquisition_GetIntTimes(self.handle, times_array, ctypes.byref(n_times)),
            "Acquisition_GetIntTimes"
        )
        return [times_array[i] for i in range(n_times.value)]

    def acquire_free_running_sequence(
        self, n_frames: int, skip_frames: int = 0, timeout_sec: float = 60.0
    ) -> np.ndarray:
        """
        Capture `n_frames` raw 16-bit images in free-running mode directly into a 3D NumPy array.
        """
        # 1. Ensure detector is in continuous Free-Running mode
        self._check(
            self.dll.Acquisition_SetFrameSyncMode(self.handle, HIS_SYNCMODE_FREE_RUNNING),
            "Acquisition_SetFrameSyncMode"
        )

        # 2. Allocate contiguous 16-bit RAM in NumPy: shape = (frames, rows, cols).
        # Zero-initializing pre-faults the memory pages (recommended in Main.c for smooth sequences).
        image_stack = np.zeros((n_frames, self.rows, self.cols), dtype=np.uint16)

        # Extract the raw C pointer (unsigned short*) to NumPy's underlying memory buffer
        buffer_ptr = image_stack.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))

        # 3. Hand that memory pointer to the DLL so frames write straight into `image_stack`
        self._check(
            self.dll.Acquisition_DefineDestBuffers(
                self.handle, buffer_ptr, n_frames, self.rows, self.cols
            ),
            "Acquisition_DefineDestBuffers"
        )

        # 4. Reset completion flag and start sequence acquisition
        self._acq_finished.clear()
        self.frames_captured = 0

        # Passing None (NULL) for offset, gain, and pixel-map pointers gives raw, uncorrected data
        self._check(
            self.dll.Acquisition_Acquire_Image(
                self.handle, n_frames, skip_frames, HIS_SEQ_ONE_BUFFER, None, None, None
            ),
            "Acquisition_Acquire_Image"
        )

        # 5. Pause Python until `_on_end_acquisition` sets the event
        if not self._acq_finished.wait(timeout=timeout_sec):
            self.dll.Acquisition_Abort(self.handle)
            raise TimeoutError(
                f"Acquisition timed out after {timeout_sec}s "
                f"(received {self.frames_captured}/{n_frames} frames)."
            )

        return image_stack


# ==============================================================================
# 4. EXAMPLE USAGE (HOW YOU USE IT IN YOUR PHYSICS SCRIPTS)
# ==============================================================================
if __name__ == "__main__":
    DLL_PATH = r"C:\XIS\SDK64\XISL.dll"  # <-- Update to your actual XISL.dll path
    gain = 0
    timing_mode = 0
    frames_number = 200

    with VarexDetector(DLL_PATH) as det:
        # Check available integration times for timing modes T0..T7
        int_times = det.get_integration_times()
        print("Available integration times:", int_times)

        # Configure Gain and Timing Mode BEFORE starting acquisition
        det.set_gain(gain)          # Set hardware gain index (0-based; check mapping to GUI Gain 1..7)
        det.set_timing_mode(timing_mode)   # 0 = Timing T0 (fastest readout)

        # Acquire frames_number raw frames in free-running mode
        print(f"Acquiring {frames_number} frames...")
        frames = det.acquire_free_running_sequence(n_frames=frames_number, skip_frames=0)

        print("Done! Array shape:", frames.shape, "| dtype:", frames.dtype)
        print("Median ADU:", np.median(frames))

        # Save directly as a NumPy file (or pass `frames` straight into your dark/linearity functions)
        np.save(r"C:\Edy\25_11_2026_Dark_Edy_Script\dark_gain2_T0_50frames.npy", frames)