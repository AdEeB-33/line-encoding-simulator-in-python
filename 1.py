import math
import matplotlib.pyplot as plt
import numpy as np

def is_valid_binary(data):
    return all(c in '01' for c in data)

def find_longest_palindrome(s):
    if not s:
        return ""
    start = end = 0
    for i in range(len(s)):
        len1 = expand_from_center(s, i, i)
        len2 = expand_from_center(s, i, i + 1)
        max_len = max(len1, len2)
        if max_len > end - start:
            start = i - (max_len - 1) // 2
            end = i + max_len // 2
    return s[start:end + 1]

def expand_from_center(s, left, right):
    while left >= 0 and right < len(s) and s[left] == s[right]:
        left -= 1
        right += 1
    return right - left - 1

# ============= ENCODING FUNCTIONS =============

def nrz_l(data): 
    return np.array([1 if bit == '1' else -1 for bit in data], dtype=int)

def nrz_i(data):
    signal = []
    current = 1
    for bit in data:
        if bit == '1': 
            current = -current 
        signal.append(current)
    return np.array(signal, dtype=int)

def manchester(data):
    signal = []
    for bit in data:
        if bit == '1':
            signal.extend([1, -1])
        else:
            signal.extend([-1, 1])
    return np.array(signal, dtype=int)

def diff_manchester(data):
    signal = []
    current = -1
    for bit in data:
        if bit == '1': 
            current = -current
        signal.extend([current, -current])
    return np.array(signal, dtype=int)

def ami(data):
    signal = []
    last = 1
    for bit in data:
        if bit == '1':
            signal.append(last)
            last = -last
        else:
            signal.append(0)
    return np.array(signal, dtype=int)

# ============= CORRECTED SCRAMBLING FUNCTIONS =============

def b8zs(data):
    """
    B8ZS scrambling for AMI encoding
    Replaces 8 consecutive zeros with special pattern: 000VB0VB
    """
    result = []
    last_polarity = 1
    consecutive_zeros = 0
    
    for bit in data:
        if bit == '1':
            result.append(last_polarity)
            last_polarity = -last_polarity
            consecutive_zeros = 0
        else:
            consecutive_zeros += 1
            if consecutive_zeros == 8:
                # Replace last 8 zeros with B8ZS pattern: 000VB0VB
                result = result[:-8]  # Remove all 8 zeros
                result.extend([0, 0, 0, last_polarity, -last_polarity, 0, -last_polarity, last_polarity])
                consecutive_zeros = 0
                # Update polarity after substitution
                last_polarity = -last_polarity
            else:
                result.append(0)
    
    return np.array(result, dtype=int)

def hdb3(data):
    """
    HDB3 scrambling for AMI encoding
    Replaces 4 consecutive zeros with special pattern to maintain even number of non-zero pulses after substitution.
    - If number of non-zero pulses after last substitution is odd: replace by 000V.
    - If even: replace by B00V.
    """
    # Convert string to list of integers
    bits = [int(bit) for bit in data]
    result = []
    last_polarity = 1
    consecutive_zeros = 0
    ones_since_last_violation = 0
    
    for bit in bits:
        if bit == 1:
            result.append(last_polarity)
            last_polarity = -last_polarity
            consecutive_zeros = 0
            ones_since_last_violation += 1
        else:
            consecutive_zeros += 1
            if consecutive_zeros == 4:
                if ones_since_last_violation % 2 == 1:  # Odd number of non-zero pulses since last violation -> 000V
                    result[-4:] = [0, 0, 0, last_polarity]
                
                else:  # Even number of non-zero pulses since last violation -> B00V
                    result[-4:] = [-last_polarity, 0, 0, last_polarity]
                    last_polarity = -last_polarity
                consecutive_zeros = 0
                ones_since_last_violation = 0  # Reset after violation
            else:
                result.append(0)
    
    return np.array(result, dtype=int)

# ============= MODULATION FUNCTIONS =============

def pcm_modulation(analog_signal, bits_per_sample=4):
    digital = ''
    analog_array = np.array(analog_signal)
    
    for sample in analog_array:
        normalized = (sample + 1.0) / 2.0
        levels = 1 << bits_per_sample
        quantized = int(normalized * (levels - 1) + 0.5)
        digital += ''.join('1' if quantized & (1 << i) else '0' for i in reversed(range(bits_per_sample)))
    return digital

def delta_modulation(analog_signal, step_size=0.2):
    digital = ''
    prev = 0.0
    analog_array = np.array(analog_signal)
    
    for sample in analog_array:
        if sample > prev:
            digital += '1'
            prev += step_size
        else:
            digital += '0'
            prev -= step_size
        prev = np.clip(prev, -1.0, 1.0)
    return digital

# ============= PLOTTING FUNCTIONS =============

def plot_signal(signal, title, data_str="", show_boundaries=False):
    if signal.size == 0:
        print("No signal to plot!")
        return

    n = len(signal)

    x_step = []
    y_step = []

    for i in range(n):
        x_step.extend([i, i + 1])
        y_step.extend([signal[i], signal[i]])

    plt.figure(figsize=(max(12, n), 6))

    plt.plot(x_step, y_step, 'b-', linewidth=3, label='Signal')

    plt.plot(np.arange(n), signal, 'ro', markersize=8, label='Bit values')

    if show_boundaries:
        for i in range(n + 1):
            plt.axvline(i, color='green', linestyle='--', alpha=0.5, linewidth=1)

    plt.title(f"{title}\nData: {data_str}", fontsize=14, fontweight='bold')
    plt.xlabel("Time (bit periods)", fontsize=12)
    plt.ylabel("Signal Level", fontsize=12)
    plt.grid(True, alpha=0.3)

    plt.ylim(-1.5, 1.5)
    plt.xlim(-0.2, n + 1)  # Adjusted to ensure the last bit is fully visible

    for i, val in enumerate(signal):
        offset = 0.2 if val >= 0 else -0.2
        plt.text(i + 0.5, val + offset, str(val), ha='center',
                 fontweight='bold', fontsize=10,
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7))

    plt.axhline(y=1, color='gray', linestyle=':', alpha=0.5, label='+1 Level')
    plt.axhline(y=-1, color='gray', linestyle=':', alpha=0.5, label='-1 Level')
    plt.axhline(y=0, color='black', linestyle='-', alpha=0.3, label='Zero Level')

    for i in range(n):
        plt.text(i + 0.5, -1.3, f'Bit {i+1}', ha='center', fontsize=9,
                 bbox=dict(boxstyle="round,pad=0.2", facecolor="lightblue", alpha=0.7))

    plt.legend(loc='upper right')
    plt.tight_layout()
    plt.show()

# ============= UTILITY FUNCTIONS =============

def get_encoding_function(choice):
    encoders = {
        1: (nrz_l, "NRZ-L"),
        2: (nrz_i, "NRZ-I"), 
        3: (manchester, "Manchester"),
        4: (diff_manchester, "Differential Manchester"),
        5: (ami, "AMI")
    }
    return encoders.get(choice, (None, "Unknown"))

def get_scrambling_function(choice):
    scramblers = {
        1: (b8zs, "B8ZS"),
        2: (hdb3, "HDB3")
    }
    return scramblers.get(choice, (None, "Unknown"))

def process_encoding(data, encoding_choice, apply_scrambling=False):
    encode_fn, name = get_encoding_function(encoding_choice)
    
    if encode_fn is None:
        return None, "Invalid encoding choice"
    
    if encoding_choice == 5 and apply_scrambling:
        try:
            scramble_choice = int(input("Choose scrambling scheme:\n1. B8ZS\n2. HDB3\nEnter choice (1/2): "))
            scramble_fn, scramble_name = get_scrambling_function(scramble_choice)
            
            if scramble_fn is not None:
                signal = scramble_fn(data)
                name += f" + {scramble_name}"
            else:
                print("Invalid scrambling choice. Proceeding without scrambling.")
                signal = encode_fn(data)
        except ValueError:
            print("Invalid input. Proceeding without scrambling.")
            signal = encode_fn(data)
    else:
        signal = encode_fn(data)
    
    return signal, name

def analyze_data(data):
    print(f"Input data: {data}")
    print(f"Longest palindrome: {find_longest_palindrome(data)}")
    
    zero_sequences = data.split('1')
    max_zeros = max(len(seq) for seq in zero_sequences) if zero_sequences else 0
    print(f"Longest zero sequence: {max_zeros}")

# ============= MAIN PROCESSING FUNCTIONS =============

def process_digital_input():
    data = input("Enter digital data (binary string): ")
    
    if not is_valid_binary(data):
        print("Invalid binary data!")
        return

    print("\nAvailable Encoding Schemes:")
    print("1. NRZ-L\n2. NRZ-I\n3. Manchester\n4. Differential Manchester\n5. AMI")
    
    try:
        choice = int(input("Choose encoding scheme (1-5): "))
    except ValueError:
        print("Invalid choice!")
        return

    apply_scrambling = choice == 5 and input("Apply scrambling? (y/n): ").lower() == 'y'
    
    signal, scheme_name = process_encoding(data, choice, apply_scrambling)
    
    if signal is None:
        print("Encoding failed!")
        return

    print(f"\n=== {scheme_name} Encoding Results ===")
    analyze_data(data)
    print(f"Encoded signal: {signal.tolist()}")

    show_bounds = choice in [3, 4]
    plot_signal(signal, scheme_name, data, show_boundaries=show_bounds)

def process_analog_input():
    print("\nAnalog Modulation\n1. PCM\n2. Delta Modulation")
    
    try:
        mod_choice = int(input("Choose technique (1/2): "))
    except ValueError:
        print("Invalid choice!")
        return

    try:
        raw_input = input("Enter analog samples (comma-separated, -1.0 to 1.0): ")
        analog_signal = [float(x.strip()) for x in raw_input.split(',')]
        
        if any(val < -1.0 or val > 1.0 for val in analog_signal):
            print("Values must be between -1.0 and 1.0")
            return
    except ValueError:
        print("Invalid input format!")
        return

    if mod_choice == 1:
        data = pcm_modulation(analog_signal)
        mod_name = "PCM"
    elif mod_choice == 2:
        data = delta_modulation(analog_signal)
        mod_name = "Delta Modulation"
    else:
        print("Invalid choice!")
        return

    print(f"\n{mod_name} digital output: {data}")
    print(f"Longest palindrome: {find_longest_palindrome(data)}")

    print("\nChoose line encoding:")
    print("1. NRZ-L\n2. NRZ-I\n3. Manchester\n4. Differential Manchester\n5. AMI")
    
    try:
        encoding_choice = int(input("Choose scheme (1-5): "))
    except ValueError:
        print("Invalid encoding choice!")
        return

    apply_scrambling = encoding_choice == 5 and input("Apply scrambling? (y/n): ").lower() == 'y'
    signal, encoding_name = process_encoding(data, encoding_choice, apply_scrambling)
    
    if signal is None:
        print("Encoding failed!")
        return

    print(f"\n=== {mod_name} → {encoding_name} ===")
    print(f"Final signal: {signal.tolist()}")
    
    plot_signal(signal, f"{mod_name} → {encoding_name}", data, show_boundaries=(encoding_choice in [3, 4]))

def main():
    print("══════════════════════════════════════════")
    print("     DIGITAL SIGNAL PROCESSING TOOL")
    print("══════════════════════════════════════════")
    
    while True:
        print("\nMain Menu:")
        print("1. Digital Input Processing")
        print("2. Analog Input Processing") 
        print("3. Exit")
        
        try:
            choice = int(input("Select option (1-3): "))
        except ValueError:
            print("Please enter a valid number!")
            continue

        if choice == 1:
            process_digital_input()
        elif choice == 2:
            process_analog_input()
        elif choice == 3:
            print("Thank you for using the tool! Goodbye!")
            break
        else:
            print("Invalid option!")

if __name__ == "__main__":
    main()
