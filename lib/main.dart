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
            '- appsales/assets/model_float16.tflite\n'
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
    String? name;
    String? company;
    String? phone;
    String? email;

    final lines = text
        .split('\n')
        .map((e) => e.trim())
        .where((e) => e.isNotEmpty)
        .toList();
    final emailRegExp = RegExp(
      r'[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}',
      caseSensitive: false,
    );
    final phoneRegExp = RegExp(
      r'(?:\+?\d{1,3}[\s.\-]?)?(?:\(?\d{2,5}\)?[\s.\-]?){2,4}\d{2,5}',
    );

    if (email == null || email.trim().isEmpty) {
      final emailMatch = emailRegExp.firstMatch(text);
      email = emailMatch?.group(0);
    }
    if (phone == null || phone.trim().isEmpty) {
      final phoneMatch = phoneRegExp.firstMatch(text);
      phone = phoneMatch?.group(0);
    }

    bool isLikelyName(String line) {
      final parts = line.split(RegExp(r'\s+')).where((p) => p.isNotEmpty).toList();
      if (parts.length < 2 || parts.length > 4) return false;
      if (line.contains('@') || phoneRegExp.hasMatch(line)) return false;
      if (!RegExp(r"^[A-Za-z .'\-]+$").hasMatch(line)) return false;
      return true;
    }

    bool isLikelyCompany(String line) {
      final lower = line.toLowerCase();
      if (lower.contains('manager') ||
          lower.contains('director') ||
          lower.contains('president') ||
          lower.contains('sales') ||
          lower.contains('region')) {
        return false;
      }
      if (line.contains('@') || phoneRegExp.hasMatch(line)) return false;
      return RegExp(r'^[A-Za-z][A-Za-z &.\-]{1,40}$').hasMatch(line);
    }

    if (name == null || name.trim().isEmpty) {
      for (var i = lines.length - 1; i >= 0; i--) {
        if (isLikelyName(lines[i])) {
          name = lines[i];
          break;
        }
      }
    }

    if (company == null || company.trim().isEmpty) {
      for (final line in lines) {
        if (line == name) continue;
        if (isLikelyCompany(line)) {
          company = line;
          break;
        }
      }
    }

    var modelStatus = 'Appsales model not ready.';
    if (_cardNerService.isReady) {
      try {
        final modelResult = await _cardNerService.extract(text);
        name = (modelResult.name != null && modelResult.name!.trim().isNotEmpty)
            ? modelResult.name
            : name;
        company =
            (modelResult.company != null && modelResult.company!.trim().isNotEmpty)
                ? modelResult.company
                : company;
        phone = (modelResult.phone != null && modelResult.phone!.trim().isNotEmpty)
            ? modelResult.phone
            : phone;
        email = (modelResult.email != null && modelResult.email!.trim().isNotEmpty)
            ? modelResult.email
            : email;
        modelStatus = 'Appsales model ready.';
      } catch (e) {
        modelStatus = 'Appsales model fallback mode.';
        debugPrint('Model extract failed, using OCR fallback: $e');
      }
    }

    setState(() {
      _appsalesStatus = modelStatus;
      _nameController.text = name ?? '';
      _companyController.text = company ?? '';
      _emailController.text = email ?? '';
      _phoneController.text = phone ?? '';
      _appsalesResultController.text = _formatAppsalesResult(
        name,
        company,
        phone,
        email,
      );
    });

    if (email != null || phone != null || name != null || company != null) {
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
