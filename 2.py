import cv2
import numpy as np

class LineDecoder:
    def __init__(self, bit_width=80):
        self.BIT_WIDTH = bit_width
        self.methods = {
            'NRZ-L': self.decode_nrz_l,
            'NRZ-I': self.decode_nrz_i,
            'Manchester': self.decode_manchester,
            'Diff Manchester': self.decode_diff_manchester,
            'AMI': self.decode_ami,
            'Pseudoternary': self.decode_pseudoternary,
            'HDB3': self.decode_hdb3,
            'B8ZS': self.decode_b8zs
        }

    def decode_image(self, path, encoding='Manchester'):
        try:
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                print("❌ Error: Image not found or unreadable!")
                return None

            print(f"📊 Image loaded: {img.shape}")
            middle_row = img.shape[0] // 2
            row = img[middle_row, :]
            print(f"📊 Row intensity range: {row.min()} to {row.max()}")

            # For HDB3 and B8ZS, we need three levels (-1, 0, 1)
            if encoding in ['HDB3', 'B8ZS', 'AMI', 'Pseudoternary']:
                # Three-level thresholding for bipolar codes
                low_threshold = 85
                high_threshold = 170
                signal = np.zeros_like(row, dtype=int)
                signal[row < low_threshold] = -1
                signal[row > high_threshold] = 1
                # Values between thresholds remain 0
            else:
                # Two-level thresholding for other codes
                threshold = 64
                signal = np.where(row > threshold, 1, -1)
            
            print(f"📊 Signal preview: {signal[:50]}...")
            unique, counts = np.unique(signal, return_counts=True)
            print(f"📊 Signal composition: {dict(zip(unique, counts))}")

            if len(unique) == 1:
                print("🔄 Signal is constant, trying inverted threshold...")
                if encoding in ['HDB3', 'B8ZS', 'AMI', 'Pseudoternary']:
                    signal = np.zeros_like(row, dtype=int)
                    signal[row < low_threshold] = 1  # Invert polarity
                    signal[row > high_threshold] = -1
                else:
                    signal = np.where(row < threshold, 1, -1)
                unique, counts = np.unique(signal, return_counts=True)
                print(f"📊 Inverted signal: {dict(zip(unique, counts))}")

            samples = []
            for i in range(0, len(signal), self.BIT_WIDTH):
                segment = signal[i:i + self.BIT_WIDTH]
                if len(segment) < self.BIT_WIDTH // 2:
                    continue
                
                if encoding in ['HDB3', 'B8ZS', 'AMI', 'Pseudoternary']:
                    # For bipolar codes, take the most common non-zero value
                    non_zero = segment[segment != 0]
                    if len(non_zero) > 0:
                        values, counts = np.unique(non_zero, return_counts=True)
                        samples.append(values[np.argmax(counts)])
                    else:
                        samples.append(0)
                else:
                    # For two-level codes
                    count_high = np.sum(segment == 1)
                    count_low = np.sum(segment == -1)
                    samples.append(1 if count_high > count_low else -1)

            print(f"🔢 Extracted {len(samples)} samples: {samples}")
            if len(samples) == 0:
                print("❌ No samples could be extracted!")
                return None

            if encoding in ['Manchester', 'Diff Manchester'] and len(samples) % 2 != 0:
                samples = samples[:-1]
                print(f"🔢 Adjusted to even samples: {len(samples)}")

            if encoding in self.methods:
                decoded_bits = self.methods[encoding](samples)
                print(f"✅ Decoded ({encoding}): {decoded_bits}")

                corrected = self.check_parity(decoded_bits)
                print(f"🛠 Corrected: {corrected}")
                return corrected
            else:
                print(f"❌ Unknown encoding: {encoding}")
                return None

        except Exception as e:
            print(f"❌ Error during decoding: {e}")
            return None

    def decode_nrz_l(self, sig):
        return ''.join('1' if s > 0 else '0' for s in sig)

    def decode_nrz_i(self, sig):
        bits = []
        prev_level = 1
        for s in sig:
            bits.append('1' if s != prev_level else '0')
            prev_level = s
        return ''.join(bits)

    def decode_manchester(self, sig):
        bits = []
        for i in range(0, len(sig) - 1, 2):
            a, b = sig[i], sig[i + 1]
            bits.append('1' if a < b else '0')
        return ''.join(bits)

    def decode_diff_manchester(self, sig):
        bits = []
        prev = sig[0] if len(sig) > 0 else 1
        for i in range(0, len(sig) - 1, 2):
            start = sig[i]
            bits.append('0' if start != prev else '1')
            prev = sig[i + 1]
        return ''.join(bits)

    def decode_ami(self, sig):
        return ''.join('1' if s != 0 else '0' for s in sig)

    def decode_pseudoternary(self, sig):
        return ''.join('0' if s != 0 else '1' for s in sig)

    def decode_hdb3(self, sig):
        """Decode HDB3 encoded signal"""
        bits = []
        i = 0
        
        while i < len(sig):
            # Check for HDB3 violation pattern (4 consecutive bits)
            if i + 3 < len(sig):
                # Pattern: B00V or 000V
                if (sig[i] != 0 and sig[i+1] == 0 and sig[i+2] == 0 and sig[i+3] != 0):
                    if sig[i] == sig[i+3]:
                        # B00V pattern - replace with 0000
                        bits.extend(['0', '0', '0', '0'])
                    else:
                        # 000V pattern - replace with 0000
                        bits.extend(['0', '0', '0', '0'])
                    i += 4
                    continue
            
            # Regular AMI decoding for single bits
            if sig[i] != 0:
                bits.append('1')
            else:
                bits.append('0')
            i += 1
        
        return ''.join(bits)

    def decode_b8zs(self, sig):
        """Decode B8ZS encoded signal"""
        bits = []
        i = 0
        
        while i < len(sig):
            # Check for B8ZS violation pattern (8 consecutive bits)
            if i + 7 < len(sig):
                # Pattern: 000VB0VB
                if (sig[i] == 0 and sig[i+1] == 0 and sig[i+2] == 0 and
                    sig[i+3] != 0 and sig[i+4] != 0 and
                    sig[i+5] == 0 and sig[i+6] != 0 and sig[i+7] != 0):
                    
                    # B8ZS pattern found - replace with 00000000
                    bits.extend(['0'] * 8)
                    i += 8
                    continue
            
            # Regular AMI decoding for single bits
            if sig[i] != 0:
                bits.append('1')
            else:
                bits.append('0')
            i += 1
        
        return ''.join(bits)

    def check_parity(self, bits):
        corrected = []
        for i in range(0, len(bits), 8):
            byte = bits[i:i+8]
            if len(byte) < 8:
                continue
            data = byte[:-1]
            parity = int(byte[-1])
            if sum(int(b) for b in data) % 2 == parity:
                corrected.append(''.join(data))
            else:
                print(f"⚠️ Parity error in byte: {byte}")
                corrected.append(''.join(data))
        return ''.join(corrected)


def main():
    print("🔤 Line Encoding Decoder")
    print("Available encodings: NRZ-L, NRZ-I, Manchester, Diff Manchester, AMI, Pseudoternary, HDB3, B8ZS")

    while True:
        try:
            path = input("\n📷 Enter image path (or 'quit' to exit): ").strip()
            if path.lower() == 'quit':
                break

            encoding = input("🔤 Enter encoding type: ").strip()
            if not encoding:
                encoding = 'Manchester'

            bit_width = input("📏 Enter bit width (default 80): ").strip()
            bit_width = int(bit_width) if bit_width else 80

            decoder = LineDecoder(bit_width=bit_width)
            result = decoder.decode_image(path, encoding)

            if result is None:
                print("\n💡 Tips:")
                print("- Check if image path is correct")
                print("- Try different encoding types")
                print("- Adjust bit_width parameter")
                print("- For HDB3/B8ZS, ensure image has clear three-level signal")
                print("- Ensure image has clear black/white signal")

        except Exception as e:
            print(f"❌ Unexpected error: {e}")


if __name__ == "__main__":
    main()