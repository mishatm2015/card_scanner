import 'package:flutter/services.dart';
import 'package:tflite_flutter/tflite_flutter.dart';
import 'package:flutter/foundation.dart';

class NerResult {
  const NerResult({
    required this.name,
    required this.company,
    required this.phone,
    required this.email,
  });

  final String? name;
  final String? company;
  final String? phone;
  final String? email;
}

class _TokenEncoding {
  const _TokenEncoding({
    required this.inputIds,
    required this.attentionMask,
    required this.words,
    required this.wordToTokenMap,
  });

  final List<int> inputIds;
  final List<int> attentionMask;
  final List<String> words;
  final List<int> wordToTokenMap;
}

class CardNerService {
  CardNerService();

  static const int _maxLen = 128;
  static const int _unkId = 100;
  static const int _clsId = 101;
  static const int _sepId = 102;
  static const int _padId = 0;

  static const List<String> _labels = [
    'O',
    'B-PER',
    'I-PER',
    'B-ORG',
    'I-ORG',
    'B-EMAIL',
    'I-EMAIL',
    'B-PHONE',
    'I-PHONE',
  ];

  Interpreter? _interpreter;
  Map<String, int> _vocab = <String, int>{};
  bool _isInitialized = false;

  bool get isReady => _isInitialized && _interpreter != null;

  Future<void> initialize() async {
    if (_isInitialized) {
      return;
    }

    _vocab = await _loadVocab('appsales/assets/vocab.txt');
    final modelData =
        await rootBundle.load('appsales/assets/model_float16.tflite');
    final modelBytes = modelData.buffer.asUint8List(
      modelData.offsetInBytes,
      modelData.lengthInBytes,
    );
    
    // Prefer plain CPU first. Some devices fail preparing this model with NNAPI.
    try {
      _interpreter = Interpreter.fromBuffer(modelBytes);
    } catch (_) {
      final xnnOptions = InterpreterOptions()..addDelegate(XNNPackDelegate());
      _interpreter = Interpreter.fromBuffer(modelBytes, options: xnnOptions);
    }
    if (kDebugMode) {
      final inputDetails = _interpreter!.getInputTensors();
      final outputDetails = _interpreter!.getOutputTensors();
      debugPrint(
        'CardNerService ready. Inputs: '
        '${inputDetails.map((t) => '${t.name}:${t.shape}').join(', ')} | '
        'Outputs: ${outputDetails.map((t) => '${t.name}:${t.shape}').join(', ')}',
      );
    }
    _isInitialized = true;
  }

  void dispose() {
    _interpreter?.close();
    _interpreter = null;
    _isInitialized = false;
  }

  Future<NerResult> extract(String text) async {
    if (!isReady || text.trim().isEmpty) {
      return const NerResult(
        name: null,
        company: null,
        phone: null,
        email: null,
      );
    }

    final encoding = _encode(text);
    final interpreter = _interpreter;
    if (interpreter == null) {
      return const NerResult(
        name: null,
        company: null,
        phone: null,
        email: null,
      );
    }

    final inputIds = encoding.inputIds.map((id) => id).toList();
    final attentionMask = encoding.attentionMask.map((m) => m).toList();

    final output = List.generate(
      1,
      (_) => List.generate(
        _maxLen,
        (_) => List<double>.filled(_labels.length, 0.0),
        growable: false,
      ),
      growable: false,
    );

    interpreter.runForMultipleInputs(
      [
        [inputIds],
        [attentionMask]
      ],
      {0: output},
    );

    final nameTokens = <String>[];
    final companyTokens = <String>[];
    final emailTokens = <String>[];
    final phoneTokens = <String>[];

    for (var wordIdx = 0; wordIdx < encoding.words.length; wordIdx++) {
      final tokenPos = encoding.wordToTokenMap[wordIdx];
      if (tokenPos >= _maxLen) {
        break;
      }

      final logits = output[0][tokenPos];
      var maxIdx = 0;
      var maxValue = logits[0];
      for (var i = 1; i < logits.length; i++) {
        if (logits[i] > maxValue) {
          maxValue = logits[i];
          maxIdx = i;
        }
      }

      final label = _labels[maxIdx];
      final word = encoding.words[wordIdx];

      if (label.contains('PER')) {
        nameTokens.add(word);
      } else if (label.contains('ORG')) {
        companyTokens.add(word);
      } else if (label.contains('EMAIL')) {
        emailTokens.add(word);
      } else if (label.contains('PHONE')) {
        phoneTokens.add(word);
      }
    }

    if (kDebugMode) {
      debugPrint(
        'NER extracted => '
        'name="${nameTokens.join(' ')}", '
        'company="${companyTokens.join(' ')}", '
        'email="${emailTokens.join(' ')}", '
        'phone="${phoneTokens.join(' ')}"',
      );
    }

    return NerResult(
      name: nameTokens.isEmpty ? null : nameTokens.join(' '),
      company: companyTokens.isEmpty ? null : companyTokens.join(' '),
      email: emailTokens.isEmpty ? null : emailTokens.join(' '),
      phone: phoneTokens.isEmpty ? null : phoneTokens.join(' '),
    );
  }

  _TokenEncoding _encode(String text) {
    final words = text.split(RegExp(r'\s+'));
    final tokens = <String>['[CLS]'];
    final wordToTokenMap = <int>[];

    for (final word in words) {
      if (word.trim().isEmpty) continue;
      final subTokens = _tokenizeWord(word);
      wordToTokenMap.add(tokens.length);
      tokens.addAll(subTokens);
    }

    tokens.add('[SEP]');

    final ids = tokens.map((t) => _vocab[t] ?? _unkId).toList();
    final mask = List<int>.filled(ids.length, 1);

    while (ids.length < _maxLen) {
      ids.add(_padId);
      mask.add(0);
    }

    return _TokenEncoding(
      inputIds: ids.take(_maxLen).toList(),
      attentionMask: mask.take(_maxLen).toList(),
      words: words.where((w) => w.trim().isNotEmpty).toList(),
      wordToTokenMap: wordToTokenMap,
    );
  }

  List<String> _tokenizeWord(String word) {
    final lowerWord = word.toLowerCase();
    
    if (_vocab.containsKey(lowerWord)) {
      return [lowerWord];
    }

    final tokens = <String>[];
    var start = 0;

    while (start < lowerWord.length) {
      var end = lowerWord.length;
      String? found;

      while (start < end) {
        final substr = lowerWord.substring(start, end);
        final candidate = start == 0 ? substr : '##$substr';

        if (_vocab.containsKey(candidate)) {
          found = candidate;
          break;
        }
        end--;
      }

      if (found == null) {
        return [lowerWord];
      }

      tokens.add(found);
      start = end;
    }

    return tokens;
  }

  Future<Map<String, int>> _loadVocab(String path) async {
    final vocabText = await rootBundle.loadString(path);
    final lines = vocabText.split('\n');
    final vocab = <String, int>{};
    for (var i = 0; i < lines.length; i++) {
      final token = lines[i].trim();
      if (token.isNotEmpty) {
        vocab[token] = i;
      }
    }
    return vocab;
  }
}
