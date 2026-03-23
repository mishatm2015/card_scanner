import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:image_picker/image_picker.dart';
import 'package:google_mlkit_text_recognition/google_mlkit_text_recognition.dart';
import 'services/card_ner_service.dart';

void main() {
  runApp(const MyApp());
}

class MyApp extends StatelessWidget {
  const MyApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Business Card Scanner',
      theme: ThemeData(
        colorScheme: ColorScheme.fromSeed(seedColor: Colors.blue),
        useMaterial3: true,
      ),
      home: const BusinessCardScanner(),
    );
  }
}

class BusinessCardScanner extends StatefulWidget {
  const BusinessCardScanner({super.key});

  @override
  State<BusinessCardScanner> createState() => _BusinessCardScannerState();
}

class _BusinessCardScannerState extends State<BusinessCardScanner> {
  final TextEditingController _nameController = TextEditingController();
  final TextEditingController _companyController = TextEditingController();
  final TextEditingController _emailController = TextEditingController();
  final TextEditingController _phoneController = TextEditingController();
  final TextEditingController _fullTextController = TextEditingController();
  final TextEditingController _dartLogicResultController = TextEditingController();
  final TextEditingController _appsalesResultController = TextEditingController();

  final ImagePicker _picker = ImagePicker();
  final CardNerService _cardNerService = CardNerService();
  bool _isProcessing = false;
  String _recognizedFullText = '';
  String _appsalesStatus = 'Appsales model not initialized yet.';

  String _formatAppsalesResult(String? name, String? company, String? phone, String? email) {
    final n = (name == null || name.trim().isEmpty) ? 'Not found' : name;
    final c = (company == null || company.trim().isEmpty) ? 'Not found' : company;
    final p = (phone == null || phone.trim().isEmpty) ? 'Not found' : phone;
    final e = (email == null || email.trim().isEmpty) ? 'Not found' : email;
    return 'Name: $n\nCompany: $c\nPhone: $p\nEmail: $e';
  }

  @override
  void initState() {
    super.initState();
    _initializeNer();
  }

  Future<void> _initializeNer() async {
    try {
      await _cardNerService.initialize();
      if (!mounted) {
        return;
      }
      setState(() {
        _appsalesStatus = 'Appsales model ready.';
        _appsalesResultController.text =
            'Model ready. Scan a card to see NAME/COMPANY result.';
      });
    } catch (e) {
      // Keep regex fallback active even if model init fails.
      if (!mounted) {
        return;
      }
      setState(() {
        _appsalesStatus = 'Appsales model failed to load.';
        _appsalesResultController.text =
            'Appsales model not loaded.\n'
            'Expected assets:\n'
            '- appsales/assets/ner_model.tflite\n'
            '- appsales/assets/vocab.txt\n'
            'Error: $e';
      });
      debugPrint('CardNerService initialize failed: $e');
    }
  }

  Future<void> _scanCard() async {
    try {
      // Show option to pick from camera or gallery
      final ImageSource? source = await showDialog<ImageSource>(
        context: context,
        builder: (context) => AlertDialog(
          title: const Text('Select Image Source'),
          content: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              ListTile(
                leading: const Icon(Icons.camera_alt),
                title: const Text('Camera'),
                onTap: () => Navigator.pop(context, ImageSource.camera),
              ),
              ListTile(
                leading: const Icon(Icons.photo_library),
                title: const Text('Gallery'),
                onTap: () => Navigator.pop(context, ImageSource.gallery),
              ),
            ],
          ),
        ),
      );

      if (source == null) return;

      setState(() {
        _isProcessing = true;
      });

      final XFile? image = await _picker.pickImage(source: source);

      if (image != null) {
        await _processImage(image.path);
      }
    } catch (e) {
      _showError('Error: ${e.toString()}');
    } finally {
      setState(() {
        _isProcessing = false;
      });
    }
  }

  Future<void> _processImage(String imagePath) async {
    try {
      final inputImage = InputImage.fromFilePath(imagePath);
      final textRecognizer = TextRecognizer(script: TextRecognitionScript.latin);

      final RecognizedText recognizedText =
          await textRecognizer.processImage(inputImage);

      String fullText = recognizedText.text;
      print('Recognized Text:\n$fullText');
      
      // Store the full recognized text
      setState(() {
        _recognizedFullText = fullText;
        _fullTextController.text = fullText;
      });

      // Extract details from the recognized text
      await _extractDetails(fullText);

      await textRecognizer.close();
    } catch (e) {
      _showError('Error processing image: ${e.toString()}');
    }
  }

  Future<void> _extractDetails(String text) async {
    final noisePatterns = [
      RegExp(r'F\d+$', caseSensitive: false),
      RegExp(r'PrtScr', caseSensitive: false),
      RegExp(r'Backspac', caseSensitive: false),
      RegExp(r'Insert|Delete', caseSensitive: false),
      RegExp(r'Sign In', caseSensitive: false),
      RegExp(r'°C|Sunny', caseSensitive: false),
      RegExp(r'Create Learn Support', caseSensitive: false),
      RegExp(r'free-business-card-maker', caseSensitive: false),
      RegExp(r'^[%&()]+$'),
    ];

    final emailRegExp = RegExp(
      r'[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}',
      caseSensitive: false,
    );
    final phoneRegExp = RegExp(
      r'(?:\+?\d{1,3}[\s.\-]?)?(?:\(?\d{2,5}\)?[\s.\-]?){2,4}\d{2,5}',
    );
    final websiteRegExp = RegExp(
      r'(?:https?:\/\/)?(?:www\.)?[A-Za-z0-9-]+\.[A-Za-z]{2,}(?:\.[A-Za-z]{2,})?',
      caseSensitive: false,
    );

    final rawLines = text
        .split('\n')
        .map((line) => line.trim())
        .where((line) => line.isNotEmpty)
        .where((line) {
          if (line.length < 2) {
            return false;
          }
          if (RegExp(r'^[^\w\s]+$').hasMatch(line)) {
            return false;
          }
          return !noisePatterns.any((pattern) => pattern.hasMatch(line));
        })
        .toList();

    String cleanPhone(String value) {
      final cleaned = value.replaceAll(RegExp(r'[^\d+]'), '');
      if (cleaned.startsWith('+')) {
        return cleaned;
      }
      return cleaned;
    }

    String? pickPhoneFromText(String source) {
      final matches = phoneRegExp.allMatches(source);
      String? best;
      for (final match in matches) {
        final candidate = cleanPhone(match.group(0) ?? '');
        final digits = candidate.replaceAll('+', '');
        if (digits.length < 7 || digits.length > 15) {
          continue;
        }
        if (best == null || digits.length > best.replaceAll('+', '').length) {
          best = candidate;
        }
      }
      return best;
    }

    String? email = emailRegExp.firstMatch(text)?.group(0);

    String? phone;
    for (final line in rawLines) {
      final lower = line.toLowerCase();
      if (lower.contains('phone') ||
          lower.contains('mobile') ||
          lower.contains('mob') ||
          lower.contains('tel') ||
          lower.contains('contact')) {
        phone = pickPhoneFromText(line);
        if (phone != null) {
          break;
        }
      }
    }
    phone ??= pickPhoneFromText(text);

    final addressKeywords = [
      'street',
      'st',
      'road',
      'rd',
      'avenue',
      'ave',
      'lane',
      'ln',
      'drive',
      'dr',
      'boulevard',
      'blvd',
      'floor',
      'fl',
      'suite',
      'ste',
      'building',
      'near',
      'behind',
      'opposite',
      'opp',
      'po box',
      'p.o',
      'pin',
      'zip',
      'city',
      'state',
    ];
    final designationKeywords = [
      'ceo',
      'cto',
      'cfo',
      'manager',
      'director',
      'founder',
      'owner',
      'engineer',
      'developer',
      'designer',
      'consultant',
      'sales',
      'marketing',
      'executive',
      'president',
      'vice president',
      'assistant',
      'officer',
      'specialist',
      'department',
    ];
    final companyKeywords = [
      'inc',
      'llc',
      'ltd',
      'limited',
      'corp',
      'corporation',
      'company',
      'co.',
      'group',
      'solutions',
      'solution',
      'systems',
      'technologies',
      'technology',
      'tech',
      'services',
      'service',
      'hospital',
      'clinic',
      'medical',
      'pharma',
      'labs',
      'school',
      'college',
      'university',
      'studio',
      'agency',
      'associates',
      'enterprises',
      'traders',
      'pvt',
      'private',
    ];

    bool hasMostlyLetters(String value) {
      final letters = RegExp(r'[A-Za-z]').allMatches(value).length;
      return letters >= (value.length * 0.55);
    }

    bool looksLikeAddress(String lowerLine) {
      return addressKeywords.any((keyword) => lowerLine.contains(keyword)) ||
          RegExp(r'\b\d{5,6}\b').hasMatch(lowerLine);
    }

    bool looksLikeDesignation(String lowerLine) {
      return designationKeywords.any((keyword) => lowerLine.contains(keyword));
    }

    bool looksLikeCompanyKeyword(String lowerLine) {
      return companyKeywords.any((keyword) => lowerLine.contains(keyword));
    }

    bool looksLikeWebsite(String line) {
      return line.toLowerCase().contains('www.') || websiteRegExp.hasMatch(line);
    }

    bool isContactLine(String line) {
      final lowerLine = line.toLowerCase();
      return emailRegExp.hasMatch(line) ||
          phoneRegExp.hasMatch(line) ||
          lowerLine.contains('email') ||
          lowerLine.contains('phone') ||
          lowerLine.contains('mobile') ||
          lowerLine.contains('mob') ||
          lowerLine.contains('tel') ||
          looksLikeWebsite(line);
    }

    int nameScore(String line, int index, List<String> allLines) {
      final lowerLine = line.toLowerCase();
      if (isContactLine(line) || looksLikeAddress(lowerLine)) {
        return -100;
      }
      if (!hasMostlyLetters(line)) {
        return -100;
      }

      final words = line.split(RegExp(r'\s+')).where((word) => word.isNotEmpty).toList();
      if (words.isEmpty || words.length > 4) {
        return -100;
      }
      if (!RegExp(r"^[A-Za-z .'\-]+$").hasMatch(line)) {
        return -100;
      }

      // Penalize generic phrases that are section headers, not names
      final genericPhrases = [
        'your support team',
        'support team',
        'contact us',
        'our team',
        'team members',
        'staff',
        'personnel',
        'taking care',
      ];
      if (genericPhrases.any((phrase) => lowerLine.contains(phrase))) {
        return -50;
      }

      var score = 0;
      if (index <= 2) {
        score += 20;
      }
      if (words.length == 2) {
        score += 35; // Two-word names are most common (First Last)
      } else if (words.length == 3) {
        score += 15; // Three words less common
      } else if (words.length == 1) {
        score += 8; // Single word names less common
      }
      if (line.length >= 4 && line.length <= 28) {
        score += 15;
      }
      if (words.every((word) => word[0] == word[0].toUpperCase())) {
        score += 25; // Proper case is strong indicator
      }
      if (line == line.toUpperCase() && words.length >= 2) {
        score -= 15; // All caps less likely to be a name
      }
      if (looksLikeCompanyKeyword(lowerLine)) {
        score -= 40;
      }
      if (looksLikeDesignation(lowerLine)) {
        score -= 20;
      }
      
      // Bonus: if next line looks like a designation, this is likely the name
      if (index + 1 < allLines.length) {
        final nextLine = allLines[index + 1].toLowerCase();
        if (looksLikeDesignation(nextLine)) {
          score += 30; // Strong indicator this is a name
        }
      }
      
      return score;
    }

    int companyScore(String line, int index) {
      final lowerLine = line.toLowerCase();
      if (isContactLine(line) || looksLikeAddress(lowerLine)) {
        return -100;
      }
      if (!hasMostlyLetters(line)) {
        return -100;
      }

      final words = line.split(RegExp(r'\s+')).where((word) => word.isNotEmpty).toList();
      if (words.isEmpty) {
        return -100;
      }
      if (!RegExp(r"^[A-Za-z0-9 .,'&()\-]+$").hasMatch(line)) {
        return -100;
      }

      // Penalize generic phrases
      final genericPhrases = [
        'your support team',
        'support team',
        'taking care',
        'contact us',
      ];
      if (genericPhrases.any((phrase) => lowerLine.contains(phrase))) {
        return -50;
      }

      var score = 0;
      if (index <= 3) {
        score += 20; // Companies often appear early
      }
      // Single word companies are common (brand names like "Ariel")
      if (words.length == 1) {
        score += 25;
      } else if (words.length >= 2) {
        score += 20;
      }
      if (line.length >= 3 && line.length <= 42) {
        score += 15;
      }
      if (line == line.toUpperCase()) {
        score += 20; // All caps often indicates company
      }
      if (looksLikeCompanyKeyword(lowerLine)) {
        score += 35;
      }
      if (looksLikeDesignation(lowerLine)) {
        score -= 25;
      }
      
      // Bonus for single-word brand names (common pattern)
      if (words.length == 1 && line.length >= 3 && line.length <= 15) {
        score += 15;
      }
      
      return score;
    }

    String? name;
    String? company;
    var bestNameScore = -100;
    var bestCompanyScore = -100;

    for (var i = 0; i < rawLines.length; i++) {
      final line = rawLines[i];
      final currentNameScore = nameScore(line, i, rawLines);
      if (currentNameScore > bestNameScore) {
        bestNameScore = currentNameScore;
        name = line;
      }

      final currentCompanyScore = companyScore(line, i);
      if (currentCompanyScore > bestCompanyScore) {
        bestCompanyScore = currentCompanyScore;
        company = line;
      }
    }

    if (bestNameScore < 20) {
      name = null;
    }
    if (bestCompanyScore < 20) {
      company = null;
    }
    if (name != null && company == name) {
      company = rawLines
          .where((line) => line != name)
          .fold<String?>(
            null,
            (best, line) {
              if (best == null) {
                return companyScore(line, rawLines.indexOf(line)) > 20 ? line : null;
              }
              return companyScore(line, rawLines.indexOf(line)) >
                      companyScore(best, rawLines.indexOf(best))
                  ? line
                  : best;
            },
          );
    }

    // Capture Dart logic results before ML model overrides
    final dartName = name;
    final dartCompany = company;
    final dartPhone = phone;
    final dartEmail = email;

    String? appsalesName;
    String? appsalesCompany;
    String? appsalesPhone;
    String? appsalesEmail;
    if (_cardNerService.isReady) {
      final mlResult = await _cardNerService.extract(text);
      appsalesName = mlResult.name;
      appsalesCompany = mlResult.company;
      // ML model tokenizer strips phone/email formatting, fall back to regex
      appsalesPhone = mlResult.phone ?? dartPhone;
      appsalesEmail = mlResult.email ?? dartEmail;
      name = mlResult.name ?? name;
      company = mlResult.company ?? company;
      phone = mlResult.phone ?? phone;
      email = mlResult.email ?? email;
      _appsalesStatus = 'Appsales model ready.';
    } else {
      _appsalesStatus = 'Appsales model not ready.';
    }

    // Update text fields
    setState(() {
      _nameController.text = name ?? '';
      _companyController.text = company ?? '';
      _emailController.text = email ?? '';
      _phoneController.text = phone ?? '';
      _dartLogicResultController.text = _formatAppsalesResult(
        dartName,
        dartCompany,
        dartPhone,
        dartEmail,
      );
      _appsalesResultController.text = _formatAppsalesResult(
        appsalesName,
        appsalesCompany,
        appsalesPhone,
        appsalesEmail,
      );
      if (!_cardNerService.isReady) {
        _appsalesResultController.text =
            'Appsales model is not ready.\n'
            'Check that ner_model.tflite exists under appsales/assets.';
      }
    });

    // Show success message
    if (email != null || phone != null || name != null) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(
          content: Text('Business card information extracted successfully!'),
          backgroundColor: Colors.green,
        ),
      );
    } else {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(
          content: Text('No information could be extracted. Please try again.'),
          backgroundColor: Colors.orange,
        ),
      );
    }
  }

  void _showError(String message) {
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        content: Text(message),
        backgroundColor: Colors.red,
      ),
    );
  }

  void _clearFields() {
    setState(() {
      _nameController.clear();
      _companyController.clear();
      _emailController.clear();
      _phoneController.clear();
      _fullTextController.clear();
      _dartLogicResultController.clear();
      _appsalesResultController.clear();
      _recognizedFullText = '';
    });
  }

  Future<void> _copyFullText() async {
    if (_recognizedFullText.isNotEmpty) {
      await Clipboard.setData(ClipboardData(text: _recognizedFullText));
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(
          content: Text('Full text copied to clipboard!'),
          backgroundColor: Colors.green,
          duration: Duration(seconds: 2),
        ),
      );
    } else {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(
          content: Text('No text to copy'),
          backgroundColor: Colors.orange,
        ),
      );
    }
  }

  @override
  void dispose() {
    _cardNerService.dispose();
    _nameController.dispose();
    _companyController.dispose();
    _emailController.dispose();
    _phoneController.dispose();
    _fullTextController.dispose();
    _dartLogicResultController.dispose();
    _appsalesResultController.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text('Business Card Scanner'),
        backgroundColor: Theme.of(context).colorScheme.inversePrimary,
        elevation: 2,
      ),
      body: SingleChildScrollView(
        padding: const EdgeInsets.all(20.0),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            // Header
            Card(
              elevation: 4,
              child: Padding(
                padding: const EdgeInsets.all(20.0),
                child: Column(
                  children: [
                    Icon(
                      Icons.business_center,
                      size: 64,
                      color: Theme.of(context).colorScheme.primary,
                    ),
                    const SizedBox(height: 16),
                    const Text(
                      'Scan Business Card',
                      style: TextStyle(
                        fontSize: 24,
                        fontWeight: FontWeight.bold,
                      ),
                    ),
                    const SizedBox(height: 8),
                    Text(
                      'Take a photo or select from gallery',
                      style: TextStyle(
                        color: Colors.grey[600],
                        fontSize: 14,
                      ),
                    ),
                  ],
                ),
              ),
            ),
            const SizedBox(height: 24),

            // Text Fields
            TextField(
              controller: _nameController,
              decoration: InputDecoration(
                labelText: 'Name',
                hintText: 'Full Name',
                prefixIcon: const Icon(Icons.person),
                border: OutlineInputBorder(
                  borderRadius: BorderRadius.circular(12),
                ),
                filled: true,
                fillColor: Colors.grey[50],
              ),
            ),
            const SizedBox(height: 16),

            TextField(
              controller: _companyController,
              decoration: InputDecoration(
                labelText: 'Company',
                hintText: 'Company Name',
                prefixIcon: const Icon(Icons.business),
                border: OutlineInputBorder(
                  borderRadius: BorderRadius.circular(12),
                ),
                filled: true,
                fillColor: Colors.grey[50],
              ),
            ),
            const SizedBox(height: 16),

            TextField(
              controller: _emailController,
              keyboardType: TextInputType.emailAddress,
              decoration: InputDecoration(
                labelText: 'Email',
                hintText: 'email@example.com',
                prefixIcon: const Icon(Icons.email),
                border: OutlineInputBorder(
                  borderRadius: BorderRadius.circular(12),
                ),
                filled: true,
                fillColor: Colors.grey[50],
              ),
            ),
            const SizedBox(height: 16),

            TextField(
              controller: _phoneController,
              keyboardType: TextInputType.phone,
              decoration: InputDecoration(
                labelText: 'Phone',
                hintText: '+1234567890',
                prefixIcon: const Icon(Icons.phone),
                border: OutlineInputBorder(
                  borderRadius: BorderRadius.circular(12),
                ),
                filled: true,
                fillColor: Colors.grey[50],
              ),
            ),
            const SizedBox(height: 16),

            // Full Recognized Text Field
            Card(
              elevation: 2,
              child: Padding(
                padding: const EdgeInsets.all(12.0),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Row(
                      mainAxisAlignment: MainAxisAlignment.spaceBetween,
                      children: [
                        const Text(
                          'All Recognized Text',
                          style: TextStyle(
                            fontSize: 16,
                            fontWeight: FontWeight.bold,
                          ),
                        ),
                        IconButton(
                          icon: const Icon(Icons.copy),
                          tooltip: 'Copy to clipboard',
                          onPressed: _copyFullText,
                          color: Theme.of(context).colorScheme.primary,
                        ),
                      ],
                    ),
                    const SizedBox(height: 8),
                    TextField(
                      controller: _fullTextController,
                      maxLines: 8,
                      minLines: 4,
                      readOnly: true,
                      decoration: InputDecoration(
                        hintText: 'Full recognized text will appear here...',
                        border: OutlineInputBorder(
                          borderRadius: BorderRadius.circular(8),
                        ),
                        filled: true,
                        fillColor: Colors.grey[50],
                        contentPadding: const EdgeInsets.all(12),
                      ),
                      style: const TextStyle(fontSize: 14),
                    ),
                  ],
                ),
              ),
            ),
            const SizedBox(height: 16),

            Card(
              elevation: 2,
              child: Padding(
                padding: const EdgeInsets.all(12.0),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    const Text(
                      'Dart Logic Result (Python → Dart)',
                      style: TextStyle(
                        fontSize: 16,
                        fontWeight: FontWeight.bold,
                      ),
                    ),
                    const SizedBox(height: 4),
                    Text(
                      'Regex & scoring algorithm (translated from Python)',
                      style: TextStyle(fontSize: 12, color: Colors.blue[700]),
                    ),
                    const SizedBox(height: 8),
                    TextField(
                      controller: _dartLogicResultController,
                      maxLines: 4,
                      minLines: 2,
                      readOnly: true,
                      decoration: InputDecoration(
                        hintText: 'Dart logic output will appear here...',
                        border: OutlineInputBorder(
                          borderRadius: BorderRadius.circular(8),
                        ),
                        filled: true,
                        fillColor: Colors.blue[50],
                        contentPadding: const EdgeInsets.all(12),
                      ),
                      style: const TextStyle(fontSize: 14),
                    ),
                  ],
                ),
              ),
            ),
            const SizedBox(height: 16),

            Card(
              elevation: 2,
              child: Padding(
                padding: const EdgeInsets.all(12.0),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    const Text(
                      'Appsales Model Result (TFLite)',
                      style: TextStyle(
                        fontSize: 16,
                        fontWeight: FontWeight.bold,
                      ),
                    ),
                    const SizedBox(height: 4),
                    Text(
                      _appsalesStatus,
                      style: TextStyle(
                        fontSize: 12,
                        color: _cardNerService.isReady ? Colors.green[700] : Colors.orange[800],
                      ),
                    ),
                    const SizedBox(height: 8),
                    TextField(
                      controller: _appsalesResultController,
                      maxLines: 3,
                      minLines: 2,
                      readOnly: true,
                      decoration: InputDecoration(
                        hintText: 'Appsales model output will appear here...',
                        border: OutlineInputBorder(
                          borderRadius: BorderRadius.circular(8),
                        ),
                        filled: true,
                        fillColor: Colors.grey[50],
                        contentPadding: const EdgeInsets.all(12),
                      ),
                      style: const TextStyle(fontSize: 14),
                    ),
                  ],
                ),
              ),
            ),
            const SizedBox(height: 32),

            // Action Buttons
            ElevatedButton.icon(
              onPressed: _isProcessing ? null : _scanCard,
              icon: _isProcessing
                  ? const SizedBox(
                      width: 20,
                      height: 20,
                      child: CircularProgressIndicator(
                        strokeWidth: 2,
                        valueColor: AlwaysStoppedAnimation<Color>(Colors.white),
                      ),
                    )
                  : const Icon(Icons.camera_alt),
              label: Text(_isProcessing ? 'Processing...' : 'Scan Business Card'),
              style: ElevatedButton.styleFrom(
                padding: const EdgeInsets.symmetric(vertical: 16),
                shape: RoundedRectangleBorder(
                  borderRadius: BorderRadius.circular(12),
                ),
                backgroundColor: Theme.of(context).colorScheme.primary,
                foregroundColor: Colors.white,
              ),
            ),
            const SizedBox(height: 12),

            OutlinedButton.icon(
              onPressed: _clearFields,
              icon: const Icon(Icons.clear),
              label: const Text('Clear All Fields'),
              style: OutlinedButton.styleFrom(
                padding: const EdgeInsets.symmetric(vertical: 16),
                shape: RoundedRectangleBorder(
                  borderRadius: BorderRadius.circular(12),
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }
}
