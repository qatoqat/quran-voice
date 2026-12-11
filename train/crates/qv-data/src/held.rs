//! The readers no training list may hold: the bench and test readers (the EveryAyah bench folders, Abdal, the
//! test2/test3/fresh long-form readers), data/dev2's (dev-onset, dev-long, dev-long2) and jumps2's test readers,
//! under every name our sources and the candidate ones use, Latin and Arabic. Two matchers that share no code:
//! `matches` (normalised keys, one inside the other at 8+ letters) against `HELD_OUT` and the bench list, and
//! `held_out_like` (a first-name and a surname token); `dropped_as` drops a reciter either one names, and a kept
//! list `held_out_like` still names fails the corpus (run-gpu.sh's own name check does not trust either).
use std::collections::HashSet;

/// Held out of every training list whatever the bench list says (an old bench-reciters.txt cannot bring them back).
pub const HELD_OUT: [&str; 55] = [
    "Adel_Kalbani__Murattal", "Bandar_Baleela__Murattal", "Idris_Abkar__Murattal",
    "Ibrahim_Akhdar_32kbps", "Nabil_Rifa3i_48kbps", "Ibrahim_Al_Akhdar", "Nabil_Ar_Rifai",
    "Muhammad_Jibreel_64kbps", "muhammad-jibril", "Khaalid_Abdullaah_al-Qahtaanee_192kbps", "Khalid al-Qahtani", "khalid_al_qahtani",
    "Ayman_Sowaid_64kbps", "Ayman Suwaid", "Ayman Rushdi Swaid", "ayman_swed", "Abdallah Abdal",
    "Abdulbadi_Ghailan__Murattal", "Ahmed_Diban__Murattal", "ahmed_deban", "Haitham_Al_Dukhin__Murattal", "haitham_al_dukhain", "Okasha_Kameny__Murattal",
    "Abdullah_Al_Qarafi__Murattal", "Ahmed_Al_Ruzaiqi__Murattal", "Ahmed Al-Rozayky", "Hamad_Sinan__Murattal", "Mohamed_Ellhidan__Murattal", "Muhammad_Al_Luhaidan__Murattal",
    "Ahmed_Al_Haddad__Murattal", "Mukhtar_Al_Hajj__Murattal", "Wadee_Hammadi_Al_Yamani__Murattal", "wadie_al_yamani",
    "عادل الكلباني", "بندر بليلة", "إدريس أبكر", "إبراهيم الأخضر", "نبيل الرفاعي", "محمد جبريل", "خالد القحطاني", "أيمن سويد", "أيمن رشدي سويد",
    "عبدالله عبدل", "عبدالبديع غيلان", "أحمد ديبان", "هيثم الدخين", "عكاشة كميني", "عبدالله القرافي", "أحمد الرزيقي", "حمد سنان", "محمد اللحيدان",
    "أحمد الحداد", "مختار الحاج", "وديع اليماني", "وديع حمادي اليماني",
];

pub type Reader = (&'static str, &'static [&'static str], &'static [&'static str]);

/// Every reader of `HELD_OUT` by name tokens: first names and surnames, as `tokens` folds them. Mohamed Ellhidan
/// may be zaib's Muhammad Al Luhaidan (per-pro.md, unresolved; اللحيدان is one name): held out under both.
pub const HELD: [Reader; 20] = [
    ("Adel_Kalbani__Murattal", &["adel", "adil", "عادل"], &["kalbani", "kalbany", "كلباني"]),
    ("Bandar_Baleela__Murattal", &["bandar", "بندر"], &["baleela", "balilah", "balila", "baleelah", "بليله"]),
    ("Idris_Abkar__Murattal", &["idris", "idrees", "ادريس"], &["abkar", "ابكر"]),
    ("Ibrahim_Akhdar", &["ibrahim", "ebrahim", "ibraheem", "ابراهيم"], &["akhdar", "akhdhar", "اخضر"]),
    ("Nabil_Rifai", &["nabil", "nabeel", "نبيل"], &["rifai", "rifa3i", "rifaai", "rifaei", "rifaee", "arrifai", "رفاعي"]),
    ("Muhammad_Jibreel", &["muhammad", "mohammad", "mohammed", "mohamed", "muhammed", "mohamad", "محمد"], &["jibreel", "jibril", "jibriel", "jebril", "gebril", "jibrel", "جبريل"]),
    ("Khaalid_al-Qahtaanee", &["khaalid", "khalid", "khaled", "خالد"], &["qahtaanee", "qahtani", "qahtany", "qahtaani", "قحطاني"]),
    ("Ayman_Sowaid", &["ayman", "aiman", "ايمن"], &["sowaid", "suwaid", "swaid", "swed", "suwayd", "sowayd", "suwed", "سويد"]),
    ("Abdallah_Abdal", &["abdallah", "abdullah", "abdullaah", "abdulla", "abdellah", "عبدالله"], &["abdal", "عبدل"]),
    ("Abdulbadi_Ghailan__Murattal", &["abdulbadi", "abdelbadi", "abdulbadie", "abdelbadie", "abdulbadee", "abdelbadee", "عبدالبديع"], &["ghailan", "ghaylan", "ghilan", "غيلان"]),
    ("Ahmed_Diban__Murattal", &["ahmed", "ahmad", "احمد"], &["diban", "deban", "dibaan", "ديبان"]),
    ("Haitham_Al_Dukhin__Murattal", &["haitham", "haytham", "هيثم"], &["dukhin", "dukhain", "dokhin", "dukheen", "dukhayn", "دخين"]),
    ("Okasha_Kameny__Murattal", &["okasha", "ukasha", "okacha", "akasha", "عكاشه"], &["kameny", "kameni", "kamini", "كميني"]),
    ("Abdullah_Al_Qarafi__Murattal", &["abdullah", "abdallah", "abdullaah", "عبدالله"], &["qarafi", "qurafi", "قرافي"]),
    ("Ahmed_Al_Ruzaiqi__Murattal", &["ahmed", "ahmad", "احمد"], &["ruzaiqi", "rozayky", "ruzayqi", "rozaiqi", "ruzayki", "rozaiki", "رزيقي"]),
    ("Hamad_Sinan__Murattal", &["hamad", "حمد"], &["sinan", "سنان"]),
    ("Mohamed_Ellhidan__Murattal", &["mohamed", "muhammad", "mohammad", "mohammed", "محمد"], &["ellhidan", "elhidan", "lhidan", "luhaidan", "lohaidan", "luhaydan", "لحيدان"]),
    ("Ahmed_Al_Haddad__Murattal", &["ahmed", "ahmad", "احمد"], &["haddad", "حداد"]),
    ("Mukhtar_Al_Hajj__Murattal", &["mukhtar", "mokhtar", "مختار"], &["hajj", "haj", "حاج"]),
    ("Wadee_Hammadi_Al_Yamani__Murattal", &["wadee", "wadie", "wadi", "wadih", "وديع"], &["yamani", "hammadi", "يماني", "حمادي"]),
];

/// Lowercase, Arabic without vowel marks or tatweel and with one alef, ya and ha (`أحمد` and `احمد` meet).
fn fold(name: &str) -> String {
    name.to_lowercase()
        .chars()
        .filter(|c| !matches!(c, '\u{064B}'..='\u{065F}' | '\u{0670}' | '\u{0640}'))
        .map(|c| match c {
            'أ' | 'إ' | 'آ' | 'ٱ' => 'ا',
            'ى' | 'ئ' => 'ي',
            'ة' => 'ه',
            'ؤ' => 'و',
            c => c,
        })
        .collect()
}

/// A reciter name without case, punctuation, style or bitrate: `Ayman_Sowaid_64kbps` and `ayman_sowaid` meet.
pub fn key(name: &str) -> String {
    let l = fold(name).replace("murattal", "");
    let l = match l.find("kbps") {
        Some(i) => format!("{}{}", l[..i].trim_end_matches(|c: char| c.is_ascii_digit()), &l[i + 4..]),
        None => l,
    };
    l.chars().filter(|c| c.is_alphanumeric()).collect()
}

/// Whether a training reciter is a bench one: the same key, or one key inside the other (8+ letters).
pub fn matches(train: &str, bench: &[String]) -> Option<String> {
    let t = key(train);
    bench.iter().find(|b| {
        let b = key(b);
        t == b || (t.chars().count().min(b.chars().count()) >= 8 && (t.contains(&b) || b.contains(&t)))
    }).cloned()
}

/// What drops a reciter from training: `matches`, else a `HELD` reader's name tokens (a spelling `HELD_OUT` lacks).
pub fn dropped_as(train: &str, bench: &[String]) -> Option<String> {
    matches(train, bench).or_else(|| held_out_like(train).map(|r| format!("{r}, by name tokens")))
}

/// `bench` and `HELD_OUT`, sorted, once each.
pub fn with_held_out(bench: &[String]) -> Vec<String> {
    let mut out: Vec<String> = bench.iter().cloned().chain(HELD_OUT.iter().map(|s| s.to_string())).collect();
    out.sort();
    out.dedup();
    out
}

/// A name's tokens, each pair of neighbours joined (`Abdul Badi`, `Al Qahtani`), and each without a leading al/el.
fn tokens(name: &str) -> HashSet<String> {
    let f = fold(name);
    let words: Vec<&str> = f.split(|c: char| !c.is_alphanumeric()).filter(|t| !t.is_empty()).collect();
    let mut out: HashSet<String> = words.iter().map(|w| w.to_string()).chain(words.windows(2).map(|p| p.concat())).collect();
    let bare: Vec<String> = out.iter().filter_map(|t| ["al", "el", "ال"].iter().find_map(|a| t.strip_prefix(a)).filter(|r| r.chars().count() >= 3).map(String::from)).collect();
    out.extend(bare);
    out
}

/// The `HELD` reader a name looks like by its tokens.
pub fn held_out_like(name: &str) -> Option<&'static str> {
    let t = tokens(name);
    HELD.iter().find(|(_, first, last)| first.iter().any(|f| t.contains(*f)) && last.iter().any(|s| t.contains(*s))).map(|r| r.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The local corpus's training readers (data/feats-c/pro, feats, feats-zaib, feats-site), bench ones aside.
    const KEPT: &str = "AbdulAzeez_al_Ahmad__Murattal AbdulBari_ath_Thubaity__Murattal AbdulKareem_Al_Hazmi__Murattal AbdulWadud_Haneef__Murattal Abdul_Basit_Murattal_192kbps Abdul_Munim_Abdul_Mubdi__Murattal Abdul_Rashid_Sufi__Murattal Abdulaziz_bin_Saleh_al_Zahrani__Murattal Abdullaah_3awwaad_Al-Juhaynee_128kbps Abdullah_Al_Buaijan__Murattal Abdullah_Al_Musa__Murattal Abdullah_Khayat__Murattal Abdulrahman_Al_Zawawi__Murattal Ahmad_Alnufais__Murattal Ahmed_Kaseb__Murattal Alaa_Aql__Murattal Alafasy_128kbps Ali_Jaber_64kbps Badr_Al_Turki__Murattal Fatih_Seferagic__Murattal Hamed_Shaker_Najad__Murattal Hudhaify_128kbps Husary_128kbps Islam_Othman__Murattal Karim_Mansoori_40kbps Khalid_Al_Jalil__Murattal MaherAlMuaiqly128kbps Mansour_Al_Salmi__Murattal Minshawy_Murattal_128kbps Mohammed_Alfaqih__Murattal Mustafa_Ismail_48kbps Noreen_Muhammad_Siddiq__Murattal Osama_Al_Safi__Murattal Parhizgar_48kbps Peshawa_Qadir_al_Kurdi__Murattal Raad_Mohammad_Al_Kurdi__Murattal Rayyan_Al_Muhaisani__Murattal Salah_Al_Budair_128kbps Salman_Obaid_Al_Mutairi__Murattal Saood_ash-Shuraym_128kbps Youssef_Al_Aidarous__Murattal abdul_basit abdullah_basfar abdullah_matroud abdulsamad abdurrahmaan_as-sudais abu_bakr_ash-shaatree ahmed_ibn_ali_al_ajamy ahmed_neana akram_alalaqimy alafasy ali_hajjaj_alsuesy aziz_alili fares_abbad ghamadi hani_rifai husary khalefa_al_tunaiji maher_al_muaiqly mahmoud_ali_al_banna menshawi minshawi mohammad_al_tablaway muhammad_abdulkareem muhammad_ayyoub muhsin_al_qasim mustafa_ismail nasser_alqatami parhizgar sahl_yassin salaah_abdulrahman_bukhatir saood_ash-shuraym yaser_salamah yasser_ad-dussary tlog";

    /// The spellings datasets.md §4 found the filter missing, others' Arabic forms, and the bench list's names.
    const SEEN: [&str; 21] = [
        "Khalid al-Qahtani", "Ayman Suwaid (Muallim)", "Ayman Rushdi Swaid", "Ahmed Al-Rozayky", "muhammad-jibril", "khalid_al_qahtani", "ayman_swed",
        "wadie_al_yamani", "haitham_al_dukhain", "ahmed_deban", "muhammad_jibreel", "khaalid_abdullaah_al-qahtaanee", "Ibrahim_Akhdar_64kbps",
        "Nabil_Ar_Rifai__Murattal", "أَيْمَن رُشْدِي سُوَيْد", "الشيخ خالد القحطاني", "محمد جبريل", "إبراهيم الأخضر", "عادل الكلباني", "وديع حمادي اليماني", "Abdallah Abdal",
    ];

    /// Spellings only the name tokens catch: `dropped_as` drops them too.
    const WEAK: [&str; 11] = [
        "Mohamed Jibril", "Khaled_AlQahtani", "Khalid Abdullah Al-Qahtani", "Adel Al Kalbani", "Bandar Balilah", "Idrees Abkar",
        "Nabil Al-Rifai", "Hamad_Al_Sinan", "Abdullah Abdal", "Abdelbadie Ghaylan", "محمد اللحيدان",
    ];

    #[test]
    fn keys_meet_across_naming_schemes() {
        assert_eq!(key("Ayman_Sowaid_64kbps"), "aymansowaid");
        assert_eq!(key("Khaalid_Abdullaah_al-Qahtaanee_192kbps"), key("khaalid_abdullaah_al-qahtaanee"));
        assert_eq!(key("Abdulbadi_Ghailan__Murattal"), "abdulbadighailan");
        assert_eq!(key("أَحْمَد ديبان"), key("احمد ديبان"));
        assert!(KEPT.split(' ').all(|n| key(n) == n.to_lowercase().replace("murattal", "").chars().filter(char::is_ascii_alphanumeric).collect::<String>() || n.contains("kbps")));
    }

    /// Every spelling seen is dropped by the filter and caught by the tokens; every kept reader passes both.
    #[test]
    fn held_readers_leave_training_under_every_name() {
        let b = with_held_out(&["Muhammad_Jibreel_64kbps".to_string()]);
        for r in SEEN.iter().chain(&HELD_OUT) {
            assert!(matches(r, &b).is_some(), "{r} stays in training");
            assert!(held_out_like(r).is_some(), "{r} not caught by its tokens");
        }
        for r in KEPT.split(' ').chain(["Ibrahim_Al_Dosary__Murattal", "Ibrahim_Walk_64kbps", "Idris", "Bandar_x", "Hani_Rifai", "هاني الرفاعي"]) {
            assert!(matches(r, &b).is_none(), "{r} left training");
            assert!(held_out_like(r).is_none(), "{r} caught as {:?}", held_out_like(r));
        }
        for r in WEAK {
            assert!(dropped_as(r, &b).is_some(), "{r} stays in training");
        }
        let names: HashSet<_> = HELD_OUT.iter().filter_map(|r| held_out_like(r)).collect();
        assert_eq!(names.len(), HELD.len());
        assert_eq!(with_held_out(&b), b);
    }
}
