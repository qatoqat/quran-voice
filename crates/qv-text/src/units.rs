/// CTC output inventory. Index 0 is the CTC blank.
pub const UNITS: [&str; 36] = [
    "_", "'", "b", "t", "th", "j", "H", "kh", "d", "dh", "r", "z", "s", "sh", "S", "D", "T", "Z",
    "E", "g", "f", "q", "k", "l", "m", "n", "h", "w", "y", "a", "i", "u", "A", "I", "U", "N",
];

pub const BLANK: u8 = 0;
pub const NUM_CLASSES: usize = UNITS.len();

pub fn id(name: &str) -> u8 {
    UNITS.iter().position(|u| *u == name).unwrap_or_else(|| panic!("unknown unit {name}")) as u8
}

pub fn name(id: u8) -> &'static str {
    UNITS[id as usize]
}

pub fn is_short_vowel(u: u8) -> bool {
    matches!(name(u), "a" | "i" | "u")
}

pub fn to_string(units: &[u8]) -> String {
    units.iter().map(|&u| name(u)).collect::<Vec<_>>().join(" ")
}

/// Consonant unit for a base Arabic letter, if it is a plain consonant.
pub fn consonant(c: char) -> Option<&'static str> {
    Some(match c {
        'ء' | 'أ' | 'إ' | 'ؤ' | 'ئ' => "'",
        'ب' => "b",
        'ت' => "t",
        'ث' => "th",
        'ج' => "j",
        'ح' => "H",
        'خ' => "kh",
        'د' => "d",
        'ذ' => "dh",
        'ر' => "r",
        'ز' => "z",
        'س' => "s",
        'ش' => "sh",
        'ص' => "S",
        'ض' => "D",
        'ط' => "T",
        'ظ' => "Z",
        'ع' => "E",
        'غ' => "g",
        'ف' => "f",
        'ق' => "q",
        'ك' => "k",
        'ل' => "l",
        'م' => "m",
        'ن' => "n",
        'ه' => "h",
        'و' => "w",
        'ي' => "y",
        _ => return None,
    })
}
