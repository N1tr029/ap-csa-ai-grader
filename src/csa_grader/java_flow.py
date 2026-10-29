"""Recovered source-block order and local bindings; no execution or grade decisions."""
import re


def block_order_facts(code):
    try:
        from tree_sitter import Language, Parser
        import tree_sitter_java
    except ImportError:
        return {'available': False, 'scope': 'Optional Java parser is unavailable'}
    source = re.sub(r'(?m)^[ \t]*Part[ \t]*\([a-z]\)[ \t]*$', lambda m: '// ' + m.group(), code)
    parser = Parser(Language(tree_sitter_java.language()))
    first = parser.parse(source.encode())
    wrapped = not any(n.type in {'class_declaration', 'interface_declaration', 'enum_declaration', 'record_declaration'} for n in first.root_node.named_children)
    if wrapped:
        source = 'class __ScoringWrapper {\n' + source + '\n}'
    data = source.encode()
    tree = parser.parse(data)
    def text(node):
        return data[node.start_byte:node.end_byte].decode(errors='replace') if node else None
    def line(node):
        return node.start_point[0] + 1 - int(wrapped)
    def owner(node):
        while node:
            if node.type in {'method_declaration', 'constructor_declaration'}:
                return node
            node = node.parent
        return None
    def same_node(left, right):
        return left is not None and right is not None and left.id == right.id
    def local_binding(node, name):
        method = owner(node)
        if method is None:
            return 'scope_unknown'
        parent = node.parent
        while parent and not same_node(parent, method):
            # Only declarations in an enclosing scope, never an earlier sibling block.
            for child in parent.named_children:
                if child.type != 'local_variable_declaration' or child.start_byte >= node.start_byte:
                    continue
                for decl in child.named_children:
                    if decl.type == 'variable_declarator' and text(decl.child_by_field_name('name')) == name:
                        return 'local_variable'
            parent = parent.parent
        params = method.child_by_field_name('parameters')
        if params:
            for param in params.named_children:
                if text(param.child_by_field_name('name')) == name:
                    return 'parameter'
        return 'no_local_or_parameter_binding_recovered; may be a preexisting field'
    def base_name(node):
        while node and node.type == 'array_access':
            node = node.child_by_field_name('array')
        return text(node) if node and node.type == 'identifier' else None
    def statement(node):
        row = {'kind': node.type, 'line': line(node)}
        if node.type in {'if_statement', 'for_statement', 'while_statement', 'enhanced_for_statement'}:
            body = node.child_by_field_name('body') or node.child_by_field_name('consequence')
            row['header'] = data[node.start_byte:(body.start_byte if body else node.end_byte)].decode(errors='replace')[:240]
        else:
            row['source'] = text(node)[:260]
        if node.type == 'expression_statement' and node.named_children:
            expression = node.named_children[0]
            if expression.type == 'assignment_expression':
                left, right = expression.child_by_field_name('left'), expression.child_by_field_name('right')
                name = base_name(left)
                row['assignment'] = {'left': text(left), 'right': text(right)}
                if name:
                    row['assignment']['base_name'] = name
                    row['assignment']['binding'] = local_binding(expression, name)
        return row
    blocks = []
    def walk(node):
        if node.type == 'block' and owner(node):
            method = owner(node)
            parent = node.parent
            context = {'kind': parent.type}
            condition = parent.child_by_field_name('condition')
            if condition:
                context['condition'] = text(condition)[:240]
            if parent.type == 'if_statement':
                context['branch'] = 'then' if same_node(parent.child_by_field_name('consequence'), node) else 'else'
            statements = [statement(child) for child in node.named_children if child.type not in {'line_comment', 'block_comment'}]
            blocks.append({'owner': text(method.child_by_field_name('name')), 'line': line(node),
                           'context': context, 'parse_error_in_block': node.has_error,
                           'statements_in_source_order': statements[:18]})
        for child in node.named_children:
            walk(child)
    walk(tree.root_node)
    return {'available': True, 'parse_errors_present': tree.root_node.has_error,
            'scope': 'Syntactic order inside each source block only; no reachability or rubric-credit claim. Branches are alternatives, not a combined execution trace. No Java executes.',
            'blocks': blocks[:30]}
