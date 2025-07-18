#!/bin/bash

# This script downloads the datasets required for the ReaLitE project.
# It requires the 'gdown' tool for downloading from Google Drive.
# Line ending conversion to CRLF is done using 'awk'.
# Install gdown using: pip install gdown

# --- Configuration ---
# Base directory where datasets will be stored (relative to script execution location)
TARGET_DIR="experiments/datasets"
FB15K_URL="https://drive.google.com/drive/folders/1n_LIOnwII3pHKpkQFJ9fWxPwbq9waIzW"
YAGO15K_URL="https://drive.google.com/drive/folders/1rfNojhzg5T42SnwwClSGGKNrbZMcGP25"
SYNTH_BASE_URL="https://raw.githubusercontent.com/moritzblum/LiteralEvaluation/main/data/Synthetic"
# Files for the synthetic dataset download
SYNTH_DL_FILES=("test.txt" "train.txt" "valid.txt" "numerical_literals.txt")
# Base names of files considered 'triple files' for CRLF conversion and YAGO modification
TRIPLE_FILE_BASENAMES=("train.txt" "valid.txt" "test.txt")

# --- Check Dependencies ---
if ! command -v gdown &> /dev/null
then
    echo "Error: 'gdown' command not found."
    echo "Please install it using: pip install gdown"
    exit 1
fi

# No longer checking for unix2dos, will use awk

# --- Create Base Directory ---
echo "Ensuring base dataset directory exists: $TARGET_DIR"
mkdir -p "$TARGET_DIR"

# --- Download FB15k-237 (Enhanced with Literals) ---
FB15K_DIR="$TARGET_DIR/fb15k237"
FB15K_LITERAL_FILE="$FB15K_DIR/numerical_literals.txt"
FB15K_DOWNLOAD_SUCCESS=false # Flag to track download status
echo "--- Downloading FB15k-237 (Enhanced) to $FB15K_DIR ---"
mkdir -p "$FB15K_DIR"
echo "Attempting download from Google Drive (requires gdown)..."
# gdown often downloads folder contents directly into the current directory when using --folder
# So we change into the target directory first
(cd "$FB15K_DIR" && gdown --folder "$FB15K_URL" && mv "FB15K-237"/* . && rm -rf "FB15K-237" && mv "literals"/* . && rm -rf "literals")

# Verification - Check for triple files AND the literal file
echo "Verifying FB15k-237 download..."
if [ -f "$FB15K_DIR/train.txt" ] && \
   [ -f "$FB15K_DIR/valid.txt" ] && \
   [ -f "$FB15K_DIR/test.txt" ] && \
   [ -f "$FB15K_LITERAL_FILE" ]; then
    echo "FB15k-237 download seems successful (found train/valid/test.txt and $FB15K_LITERAL_FILE)."
    FB15K_DOWNLOAD_SUCCESS=true
else
    echo "Warning: FB15k-237 download might have failed or the structure/files are unexpected."
    if ! [ -f "$FB15K_LITERAL_FILE" ]; then
     echo "  Specifically, the literal file was not found at: $FB15K_LITERAL_FILE"
    fi
    echo "Please manually check the folder '$FB15K_DIR' and the Google Drive link if issues persist."
    echo "Expected files: train.txt, valid.txt, test.txt, and numerical_literals.txt."
fi
echo "--------------------------------------------------"


# --- Download YAGO15k (Enhanced with Literals) ---
YAGO15K_DIR="$TARGET_DIR/yago15k"
YAGO15K_LITERAL_FILE="$YAGO15K_DIR/numerical_literals.txt"
YAGO_DOWNLOAD_SUCCESS=false # Reset flag for YAGO
echo "--- Downloading YAGO15k (Enhanced) to $YAGO15K_DIR ---"
mkdir -p "$YAGO15K_DIR"
echo "Attempting download from Google Drive (requires gdown)..."
(cd "$YAGO15K_DIR" && gdown --folder "$YAGO15K_URL" && mv "YAGO15K"/* . && rm -rf "YAGO15K" && mv "literals"/* . && rm -rf "literals")

# Verification - Check for triple files AND the literal file
echo "Verifying YAGO15k download..."
if [ -f "$YAGO15K_DIR/train.txt" ] && \
   [ -f "$YAGO15K_DIR/valid.txt" ] && \
   [ -f "$YAGO15K_DIR/test.txt" ] && \
   [ -f "$YAGO15K_LITERAL_FILE" ]; then
    echo "YAGO15k download seems successful (found train/valid/test.txt and $YAGO15K_LITERAL_FILE)."
    YAGO_DOWNLOAD_SUCCESS=true
else
    echo "Warning: YAGO15k download might have failed or the structure/files are unexpected."
     if ! [ -f "$YAGO15K_LITERAL_FILE" ]; then
      echo "  Specifically, the literal file was not found at: $YAGO15K_LITERAL_FILE"
     fi
    echo "Please manually check the folder '$YAGO15K_DIR' and the Google Drive link if issues persist."
    echo "Expected files: train.txt, valid.txt, test.txt, and numerical_literals.txt."
fi
echo "--------------------------------------------------"


# --- Modify YAGO15k files to surround entity and relation labels with "<" and ">" ---
MODIFICATION_SUCCESS=false # Assume failure unless all steps succeed
if [ "$YAGO_DOWNLOAD_SUCCESS" = true ]; then
    echo "Modifying YAGO15k files to surround entities/relations with <>..."
    MODIFICATION_ERRORS=0 # Track errors during modification

    # Modify triple files
    for file_base in "${TRIPLE_FILE_BASENAMES[@]}"; do
        FILE_PATH="$YAGO15K_DIR/$file_base"
        if [ -f "$FILE_PATH" ]; then
            echo "Processing $FILE_PATH for <> wrapping..."
            TEMP_FILE=$(mktemp "$YAGO15K_DIR/temp_wrap.XXXXXX")
             if [ -z "$TEMP_FILE" ] || ! [ -e "$TEMP_FILE" ]; then echo "Error: mktemp failed for <> wrap"; ((MODIFICATION_ERRORS++)); continue; fi
            # Use awk: wrap subject, predicate, and object
            awk -F'\t' 'BEGIN {OFS="\t"} { $1="<"$1">"; $2="<"$2">"; $3="<"$3">"; print }' "$FILE_PATH" > "$TEMP_FILE"
            if [ $? -eq 0 ] && [ -s "$TEMP_FILE" ]; then
                mv "$TEMP_FILE" "$FILE_PATH"
                if [ $? -ne 0 ]; then echo "Error: mv failed for $FILE_PATH <> wrap"; ((MODIFICATION_ERRORS++)); rm -f "$TEMP_FILE"; else echo "Successfully modified $FILE_PATH."; fi
            else
                echo "Error: Failed to modify $FILE_PATH using awk for <> wrap."
                rm -f "$TEMP_FILE" # Clean up temp file on error
                ((MODIFICATION_ERRORS++))
            fi
        else
            echo "Warning: File $FILE_PATH not found for <> modification."
            ((MODIFICATION_ERRORS++))
        fi
    done

    # Modify the numerical literals file (wrap entity and attribute)
    LITERAL_FILE_PATH="$YAGO15K_LITERAL_FILE"
     if [ -f "$LITERAL_FILE_PATH" ]; then
         echo "Processing $LITERAL_FILE_PATH for <> wrapping..."
         TEMP_FILE=$(mktemp "$YAGO15K_DIR/temp_lit.XXXXXX")
         if [ -z "$TEMP_FILE" ] || ! [ -e "$TEMP_FILE" ]; then echo "Error: mktemp failed for literal <> wrap"; ((MODIFICATION_ERRORS++)); else
             awk -F'\t' 'BEGIN {OFS="\t"} { $1="<"$1">"; $2="<"$2">"; print }' "$LITERAL_FILE_PATH" > "$TEMP_FILE"
             if [ $? -eq 0 ] && [ -s "$TEMP_FILE" ]; then
                mv "$TEMP_FILE" "$LITERAL_FILE_PATH"
                if [ $? -ne 0 ]; then echo "Error: mv failed for $LITERAL_FILE_PATH <> wrap"; ((MODIFICATION_ERRORS++)); rm -f "$TEMP_FILE"; else echo "Successfully modified $LITERAL_FILE_PATH."; fi
             else
                 echo "Error: Failed to modify $LITERAL_FILE_PATH using awk for <> wrap."
                 rm -f "$TEMP_FILE"
                 ((MODIFICATION_ERRORS++))
             fi
         fi
    else
         echo "Warning: File $LITERAL_FILE_PATH not found for <> modification."
         ((MODIFICATION_ERRORS++))
    fi

    if [ "$MODIFICATION_ERRORS" -eq 0 ]; then
        echo "YAGO15k <> modification seems successful."
        MODIFICATION_SUCCESS=true # Only set if no errors occurred
    else
        echo "Warning: $MODIFICATION_ERRORS error(s) occurred during YAGO15k <> modification."
        MODIFICATION_SUCCESS=false
    fi
else
    echo "Skipping YAGO15k <> modification because download verification failed."
    MODIFICATION_SUCCESS=false # Ensure flag is false if download failed
fi
# --- End YAGO15k Modification ---


# Final Verification for YAGO15k (post-modification, pre-CRLF)
echo "Verification for YAGO15k post-modification..."
if [ "$YAGO_DOWNLOAD_SUCCESS" = true ] && \
   [ "$MODIFICATION_SUCCESS" = true ] && \
   [ -f "$YAGO15K_DIR/train.txt" ] && \
   grep -q '^<.*\t<.*\t<.*' "$YAGO15K_DIR/train.txt"; then # Check if first line looks modified
    echo "YAGO15k download and modification seem successful."
elif [ "$YAGO_DOWNLOAD_SUCCESS" = true ] && [ "$MODIFICATION_SUCCESS" = true ]; then
    echo "Warning: YAGO15k files found, but modification check failed (entities in train.txt might not be wrapped in <>)."
elif [ "$YAGO_DOWNLOAD_SUCCESS" = true ]; then
    echo "Warning: YAGO15k files downloaded, but the <> modification step failed or was skipped."
else
    echo "Warning: YAGO15k download failed or files are missing."
    if ! [ -f "$YAGO15K_LITERAL_FILE" ]; then
        echo "  Specifically, the literal file was not found at: $YAGO15K_LITERAL_FILE"
    fi
fi
echo "--------------------------------------------------"


# --- Download FB15k-237 Synthetic Literal Evaluation ---
SYNTH_DIR="$TARGET_DIR/fb15k237_synthetic_lit_eval"
SYNTH_DOWNLOAD_SUCCESS=false
echo "--- Downloading FB15k-237 Synthetic Literal Evaluation dataset to $SYNTH_DIR ---"
mkdir -p "$SYNTH_DIR"
echo "Downloading files from GitHub..."

SUCCESS_COUNT=0
for file in "${SYNTH_DL_FILES[@]}"; do
    echo "Downloading $file..."
    wget -nv --no-check-certificate -O "$SYNTH_DIR/$file" "$SYNTH_BASE_URL/$file"
    if [ $? -eq 0 ] && [ -s "$SYNTH_DIR/$file" ]; then
        ((SUCCESS_COUNT++))
    else
        echo "Warning: Failed to download or received empty file for $file from $SYNTH_BASE_URL/$file"
    fi
done

# Verification
echo "Verifying FB15k-237 Synthetic download..."
if [ "$SUCCESS_COUNT" -eq "${#SYNTH_DL_FILES[@]}" ]; then
    echo "FB15k-237 Synthetic download seems successful."
    SYNTH_DOWNLOAD_SUCCESS=true
else
    echo "Warning: FB15k-237 Synthetic download might be incomplete. Expected ${#SYNTH_DL_FILES[@]} files, downloaded $SUCCESS_COUNT successfully."
    echo "Please check the folder '$SYNTH_DIR'."
fi
echo "--------------------------------------------------"


# --- Convert All Triple Files to CRLF using awk ---
echo "--- Converting relevant triple files to CRLF line endings using awk ---"

# Build the list of files to potentially convert (full paths)
ALL_TRIPLE_FILES_TO_CONVERT=()

# Add FB15k-237 triple files if download was successful
if [ "$FB15K_DOWNLOAD_SUCCESS" = true ]; then
    for file_base in "${TRIPLE_FILE_BASENAMES[@]}"; do
        ALL_TRIPLE_FILES_TO_CONVERT+=("$FB15K_DIR/$file_base")
    done
    # Also add the literal file for conversion
    ALL_TRIPLE_FILES_TO_CONVERT+=("$FB15K_LITERAL_FILE")
fi

# Add YAGO15k triple files if download AND modification were successful
if [ "$YAGO_DOWNLOAD_SUCCESS" = true ] && [ "$MODIFICATION_SUCCESS" = true ]; then
    for file_base in "${TRIPLE_FILE_BASENAMES[@]}"; do
        ALL_TRIPLE_FILES_TO_CONVERT+=("$YAGO15K_DIR/$file_base")
    done
    # Also add the literal file for conversion
    ALL_TRIPLE_FILES_TO_CONVERT+=("$YAGO15K_LITERAL_FILE")
fi

# Add Synthetic triple files if download was successful
if [ "$SYNTH_DOWNLOAD_SUCCESS" = true ]; then
    for file_base in "${TRIPLE_FILE_BASENAMES[@]}"; do
         # Check if the file actually exists before adding
         if [ -f "$SYNTH_DIR/$file_base" ]; then
            ALL_TRIPLE_FILES_TO_CONVERT+=("$SYNTH_DIR/$file_base")
         fi
        # Also add the literal file for conversion
        ALL_TRIPLE_FILES_TO_CONVERT+=("$SYNTH_DIR/numerical_literals.txt")
    done
fi

CONVERSION_ERRORS=0
PROCESSED_COUNT=0
SKIPPED_COUNT=0

echo "Attempting CRLF conversion using awk for identified triple files..."

for FILE_PATH in "${ALL_TRIPLE_FILES_TO_CONVERT[@]}"; do
    if [ -f "$FILE_PATH" ]; then
        ((PROCESSED_COUNT++))
        echo "Converting $FILE_PATH to CRLF..."
        # Create temp file in the same directory to ensure 'mv' works across filesystems
        TEMP_FILE=$(mktemp "$(dirname "$FILE_PATH")/temp_crlf.XXXXXX")

        if [ -z "$TEMP_FILE" ] || ! [ -e "$TEMP_FILE" ]; then # Check mktemp success more reliably
             echo "Error: Failed to create temporary file for $FILE_PATH."
             ((CONVERSION_ERRORS++))
             continue # Skip to next file
        fi

        # Perform conversion using awk: remove existing \r$, print line with \r\n
        # Redirect stderr to /dev/null to suppress potential awk warnings if needed
        awk '{ sub(/\r$/,""); printf "%s\r\n", $0 }' "$FILE_PATH" > "$TEMP_FILE" 2>/dev/null
        AWK_EXIT_CODE=$?

        if [ $AWK_EXIT_CODE -eq 0 ] && [ -s "$TEMP_FILE" ]; then
            # Awk succeeded and produced non-empty output, now replace original
            mv "$TEMP_FILE" "$FILE_PATH"
            if [ $? -ne 0 ]; then
                echo "Error: Failed to move temp file to overwrite $FILE_PATH."
                ((CONVERSION_ERRORS++))
                rm -f "$TEMP_FILE" # Still try to clean up temp file
            fi
            # Success, temp file moved/renamed, nothing else to do
        else
            # Awk failed or produced empty output
            echo "Error: awk conversion failed (exit code $AWK_EXIT_CODE) or produced empty file for $FILE_PATH."
            ((CONVERSION_ERRORS++))
            rm -f "$TEMP_FILE" # Clean up failed temp file
        fi
    else
        # This case means the file existed when the list was built but disappeared. Unlikely but possible.
        echo "Skipping $FILE_PATH (file not found during conversion loop)."
        ((SKIPPED_COUNT++))
    fi
done

echo "CRLF conversion process using awk completed."
echo "Attempted conversion for ${#ALL_TRIPLE_FILES_TO_CONVERT[@]} files."
echo "Processed: $PROCESSED_COUNT files."
if [ "$SKIPPED_COUNT" -gt 0 ]; then
    echo "Skipped (not found): $SKIPPED_COUNT files."
fi
if [ "$CONVERSION_ERRORS" -eq 0 ]; then
     echo "CRLF conversion completed without errors for processed files."
else
     echo "Warning: $CONVERSION_ERRORS error(s) occurred during CRLF conversion."
fi
echo "--------------------------------------------------"


echo "Dataset download and processing finished."
echo "Check the '$TARGET_DIR' directory for the datasets."
echo "If you encountered issues, check dependencies ('gdown'), network connection,"
echo "and Google Drive/GitHub links."
echo "Make sure to give execution permission to this script: chmod +x download_datasets.sh"