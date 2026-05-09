#!/bin/bash

# To run this script, first run "chmod +x test.sh" to make it executable

# This is a script testing the rank-computation pipline
# It is recommended to run it before every commit!

# Optional first argument: CUDA architecture number (e.g. 120 for compute_120/sm_120)
# ada-31: 120 (default)
# ada-29: 89
CUDA_ARCH="${1:-120}"

if ! [[ "$CUDA_ARCH" =~ ^[0-9]+$ ]]; then
    echo "Usage: $0 [CUDA_ARCH_NUMBER]"
    echo "Example: $0 120"
    exit 1
fi

# Variable to track overall success
ALL_PASSED=true
SUMMARY=()

echo "TESTING RANK-COMPUTATION PIPELINE"
echo "---------------------------"

echo "Compiling CUDA code..."
cd cuda_test
if ! /usr/local/cuda/bin/nvcc cuvseq_int.cu -o cuvseq_int -gencode=arch=compute_${CUDA_ARCH},code=sm_${CUDA_ARCH} > /dev/null; then
    echo "❌ CUDA compilation failed!"
    exit 1
fi
cd .. 

echo "Compiling Rust code..."
if ! cargo build -q --release > /dev/null 2>&1; then
    echo "❌ Rust compilation failed!"
    exit 1
fi

echo "---------------------------"

# ---------------------------------------------------------
# Define test cases here!
# Format: MATRIX_NAME V_ARGUMENT EXPECTED_RESULT TIME_BETWEEN_WRITES DIMENSIONS
# ---------------------------------------------------------
TEST_CASES="
contractD10_6           16      6       3600    7x13
contractD10_7           8       104     3600    182x168
pruned_dc_ah1_r5_f2     8       1072    3600    1371x1581
pruned_dc_ah1_r5_f3     8       3693    3600    5829x4628
pruned_dc_ah1_r5_f4     8       8442    3600    15526x9671
pruned_dc_ah1_r5_f6     8       13600   3600    33227x14082
contractD12_9           4       27305   3600    65390x38616
contractD12_10          2       197569  5       712762x242778
"


# Function to run a single test case
run_test_case() {
    local MATRIX="$1"
    local V_VAL="$2"
    local EXPECTED="$3"
    local TIME="$4"
    local DIMENSIONS="$5"

    #echo "Testing matrix: $MATRIX with -v $V_VAL and size $DIMENSIONS"

    # Define the dynamic file paths for this specific test
    local TXT_FILE="./testing/${MATRIX}.txt"
    local WDM_FILE="./testing/${MATRIX}.txt_${V_VAL}.wdm"
    local STOP_FILE="./testing/${MATRIX}.txt_${V_VAL}.wdm.stop"
    local RESULT_FILE="./testing/${MATRIX}.txt_${V_VAL}_result.txt"

    # Clean up old files for this specific test
    rm -f "$WDM_FILE" "$RESULT_FILE" "$STOP_FILE"

    echo "testing matrix $MATRIX with dimensions $DIMENSIONS and -v $V_VAL"
    echo "running CUDA & Rust in parallel..."

    # Run CUDA program in the background
    (
      nice -n 7 cuda_test/cuvseq_int "$TXT_FILE" -v "$V_VAL" -d 0 -s "$TIME" -o > /dev/null
    ) &
    local CUDA_PID=$!

    # Run Rust program in the background
    (
      # Give CUDA a tiny head start to create the .wdm file structure if needed,
      # but they are still running in parallel.
      sleep 0.1 
      nice -n 7 ./target/release/rust_rank "$WDM_FILE" 
    ) &
    local RUST_PID=$!


    # Wait for whichever process exits first
    wait -n "$CUDA_PID" "$RUST_PID"
    local FIRST_EXIT=$?

    local CUDA_EXIT_CODE
    local RUST_EXIT_CODE
    local ROOT_CAUSE=""

    if ! kill -0 "$CUDA_PID" 2>/dev/null; then
        # CUDA finished first
        CUDA_EXIT_CODE=$FIRST_EXIT
        if [ $CUDA_EXIT_CODE -ne 0 ]; then
            # CUDA crashed — kill Rust to avoid it blocking forever on the .wdm file
            kill "$RUST_PID" 2>/dev/null
            ROOT_CAUSE="CUDA (exit $CUDA_EXIT_CODE)"
        fi
        wait "$RUST_PID"
        RUST_EXIT_CODE=$?
    else
        # Rust finished first
        RUST_EXIT_CODE=$FIRST_EXIT
        if [ $RUST_EXIT_CODE -ne 0 ]; then
            # Rust crashed — no .stop file will be written, so kill CUDA
            kill "$CUDA_PID" 2>/dev/null
            ROOT_CAUSE="Rust (exit $RUST_EXIT_CODE)"
        fi
        # If Rust exited 0 it wrote the .stop file; CUDA will terminate on its own
        wait "$CUDA_PID"
        CUDA_EXIT_CODE=$?
    fi

    if [ $CUDA_EXIT_CODE -ne 0 ] || [ $RUST_EXIT_CODE -ne 0 ]; then
        if [ -n "$ROOT_CAUSE" ]; then
            echo "  ❌ Execution failed: $ROOT_CAUSE crashed"
            SUMMARY+=("  ❌ $MATRIX: Failed ($ROOT_CAUSE crashed)")
        else
            echo "  ❌ Execution failed (CUDA: $CUDA_EXIT_CODE, Rust: $RUST_EXIT_CODE)"
            SUMMARY+=("  ❌ $MATRIX: Failed (execution error — CUDA: $CUDA_EXIT_CODE, Rust: $RUST_EXIT_CODE)")
        fi
        return 1
    fi

    if [ ! -f "$RESULT_FILE" ]; then
        echo "  ❌ Result file missing!"
        SUMMARY+=("  ❌ $MATRIX: Failed (result file missing)")
        return 1
    fi

    # Read the result, stripping all text (like "Rank:") and whitespace, leaving only digits
    local ACTUAL_RESULT
    ACTUAL_RESULT=$(cat "$RESULT_FILE" | tr -cd '0-9')

    # Handle case where no number was written to the result file
    if [ -z "$ACTUAL_RESULT" ]; then
        echo "  ❌ Test Failed on $MATRIX: result file contained no number!"
        SUMMARY+=("  ❌ $MATRIX: Failed (no result number returned)")
        return 1
    fi

    # Verify
    if [ "$ACTUAL_RESULT" -le "$EXPECTED" ]; then
        diff=$((EXPECTED - ACTUAL_RESULT))
        echo "  ✅ Passed (Lower-Bound: $ACTUAL_RESULT, Actual Rank: $EXPECTED, Difference: $diff)"
        SUMMARY+=("  ✅ $MATRIX: Passed (Lower-Bound: $ACTUAL_RESULT, Actual Rank: $EXPECTED, Difference: $diff)")
    else
        echo "  ❌ Test Failed on $MATRIX!"
        echo "     Expected: $EXPECTED"
        echo "     Got:      $ACTUAL_RESULT"
        SUMMARY+=("  ❌ $MATRIX: Failed (Expected: $EXPECTED, Got: $ACTUAL_RESULT)")
        return 1
    fi

    # Clean up files
    rm -f "$WDM_FILE" "$RESULT_FILE" "$STOP_FILE"
    return 0
}


# Read the test cases line by line
while read -r MATRIX V_VAL EXPECTED TIME DIMENSIONS; do
    # Skip empty lines
    if [ -z "$MATRIX" ]; then
        continue
    fi

    # Run the test case function
    if ! run_test_case "$MATRIX" "$V_VAL" "$EXPECTED" "$TIME" "$DIMENSIONS"; then
       ALL_PASSED=false
       echo "--- Continuing to next test case ---"
    fi

    echo "---------------------------"

done <<< "$TEST_CASES"

# Final status check
if [ "$ALL_PASSED" = true ]; then
    echo "All tests passed successfully:"
else
    echo "❌ Some tests failed:"
fi

# Print summary
for line in "${SUMMARY[@]}"; do
    echo "$line"
done
echo "---------------------------"

if [ "$ALL_PASSED" = true ]; then
    exit 0
else
    exit 1
fi

